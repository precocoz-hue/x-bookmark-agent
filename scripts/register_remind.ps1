# 텔레그램 리마인드를 매일 오전 8시에 자동 실행하도록 등록한다.
# 다시 실행하면 같은 이름의 작업을 새 설정으로 바꾼다 (두 개가 생기지 않음).
$ErrorActionPreference = "Stop"

$TaskName = "XBookmarkRemind"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\pythonw.exe"   # pythonw = 검은 창 없이 실행
$Log = Join-Path $Root "data\logs\remind_log.txt"

if (-not (Test-Path $Python)) {
    Write-Host "멈췄어요: 가상환경을 찾지 못했어요. $Python"
    exit 1
}
$Zone = (Get-TimeZone).Id
if ($Zone -ne "Korea Standard Time") {
    Write-Host "멈췄어요: PC 시간대가 한국이 아니에요. ($Zone)"
    exit 1
}

$Action = New-ScheduledTaskAction -Execute $Python -Argument "-m src.main remind daily" -WorkingDirectory $Root
$Trigger = New-ScheduledTaskTrigger -Daily -At "08:00"
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30)

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
Write-Host "등록 완료: $TaskName"
Write-Host ("다음 실행: {0:yyyy-MM-dd HH:mm}" -f (Get-ScheduledTaskInfo -TaskName $TaskName).NextRunTime)

# 오전 7시 전에는 프로그램이 글을 보내지 않으므로, 이때만 바로 한 번 돌려 본다.
if ((Get-Date).ToString("HH:mm") -ge "06:55") {
    Write-Host "지금 돌리면 글이 실제로 나가므로 시험 실행은 건너뛰었어요."
    exit 0
}
Write-Host "시험 실행 중이에요 (글은 보내지 않아요)..."
$Before = if (Test-Path $Log) { (Get-Item $Log).Length } else { 0 }
Start-ScheduledTask -TaskName $TaskName
$Done = $false
foreach ($i in 1..30) {
    Start-Sleep -Seconds 2
    $Size = if (Test-Path $Log) { (Get-Item $Log).Length } else { 0 }
    if ($Size -gt $Before -and (Get-ScheduledTask -TaskName $TaskName).State -ne "Running") {
        $Done = $true
        break
    }
}
if (-not $Done) {
    $Code = (Get-ScheduledTaskInfo -TaskName $TaskName).LastTaskResult
    Write-Host "멈췄어요: 1분 안에 시험 실행이 끝나지 않았어요. (결과 코드 $Code)"
    exit 1
}
$Text = Get-Content $Log -Raw -Encoding UTF8
Write-Host $Text.Substring($Text.LastIndexOf("#####", $Text.LastIndexOf("#####") - 1))
