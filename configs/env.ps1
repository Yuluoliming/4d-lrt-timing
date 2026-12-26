# OFFSET-4D environment for PowerShell sessions.  Dot-source it:  . E:\Q4D-LRT\configs\env.ps1
# Points every cache and temp directory a tool might fill at E:\Q4D-LRT\.cache, activates the project venv,
# and prints a C:/E: free-space snapshot.  Nothing here writes to C:.
$Q4D = "E:\Q4D-LRT"
$C = "$Q4D\.cache"
$env:Q4D_ROOT              = $Q4D
$env:PIP_CACHE_DIR         = "$C\pip"
$env:HF_HOME               = "$C\hf"
$env:HF_DATASETS_CACHE     = "$C\hf\datasets"
$env:HUGGINGFACE_HUB_CACHE = "$C\hf\hub"
$env:XDG_CACHE_HOME        = "$C\xdg"
$env:NUMBA_CACHE_DIR       = "$C\numba"
$env:MPLCONFIGDIR          = "$C\mpl"
$env:PYTHONPYCACHEPREFIX   = "$C\pycache"
$env:TMP                   = "$C\tmp"
$env:TEMP                  = "$C\tmp"
$env:COLLIDERML_CACHE      = "$C\colliderml"
$env:PYTHONPATH            = "$Q4D\src"
foreach ($d in 'pip','hf','xdg','numba','mpl','pycache','tmp','colliderml') { New-Item -ItemType Directory -Force "$C\$d" | Out-Null }
if (Test-Path "$Q4D\.venv\Scripts\Activate.ps1") { . "$Q4D\.venv\Scripts\Activate.ps1" }
Get-PSDrive C, E | ForEach-Object { "{0}: free {1:N1} GB" -f $_.Name, ($_.Free / 1GB) }
