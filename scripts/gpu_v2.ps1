# Windows WDDM process-level memory samples. No process IDs in the public report.
param([int]$Minutes=25)
$until=(Get-Date).AddMinutes($Minutes)
$stats=@{}
while((Get-Date) -lt $until) {
    $active=(Invoke-RestMethod http://127.0.0.1:11439/api/ps).models
    if($active.Count -eq 1){
        $model=$active[0]
        $key=$model.name
        $runner=@(Get-Process -Name llama-server -ErrorAction SilentlyContinue)
        if($runner.Count -eq 1 -and $key -in 'qwen3.5:9b','gemma4:12b','qwen3:8b-q4_K_M'){
            $mask='pid_'+$runner[0].Id+'_luid_*'
            $mem=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object {$_.Name -like $mask} | Sort-Object DedicatedUsage -Descending | Select-Object -First 1
            if ($mem -and $mem.DedicatedUsage -gt 0 -and $key -eq (Invoke-RestMethod http://127.0.0.1:11439/api/ps).models[0].name){
                if(!$stats.ContainsKey($key)){$stats[$key]=@{dedicated=0;shared=0;samples=0}}
                $s=$stats[$key]
                $s.samples++
                if($mem.DedicatedUsage -gt $s.dedicated){$s.dedicated=$mem.DedicatedUsage}
                if($mem.SharedUsage -gt $s.shared){$s.shared=$mem.SharedUsage}
                $stats|ConvertTo-Json|Set-Content -Encoding utf8NoBOM reproduction/v2/gpu.json
            }
        }
    }
    if ($stats.Count -eq 3 -and @($stats.Values|Where-Object {$_.samples -lt 3}).Count -eq 0){break}
    Start-Sleep -Seconds 3
}
