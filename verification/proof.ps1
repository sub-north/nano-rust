param(
  [Parameter(Mandatory=$true)][string]$Name,
  [Parameter(Mandatory=$true)][string]$Log,
  [Parameter(Mandatory=$true)][int]$ExitCode,
  [Parameter(Mandatory=$true)][string]$Output
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing.Common
$lines = Get-Content -LiteralPath $Log |
  Where-Object { $_ -match '^(PASS |test result:|Ran \d+ test|OK$|FAILED|error:)' } |
  ForEach-Object { $_ -replace '([A-Za-z]:[\\/]|/home/|/workspace/)\S+', '[path omitted]' } |
  Select-Object -Last 12
$lines = @($lines | Where-Object { $_ })
if (!$lines.Count) { $lines = @('No summary lines. See the accompanying raw log.') }
$status = if ($ExitCode -eq 0) { 'PASS' } else { 'NONZERO' }
$color = if ($ExitCode -eq 0) { '#a8dfad' } else { '#ffc789' }
$bitmap = [Drawing.Bitmap]::new(1080, 230 + 29 * $lines.Count)
$graphics = [Drawing.Graphics]::FromImage($bitmap)
$brush = [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml('#e4dded'))
$accent = [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($color))
$strong = [Drawing.Font]::new('Segoe UI', 26, [Drawing.FontStyle]::Bold)
$text = [Drawing.Font]::new('Segoe UI', 15)
$mono = [Drawing.Font]::new('Consolas', 11)
try {
  $graphics.Clear([Drawing.ColorTranslator]::FromHtml('#191320'))
  $graphics.DrawString('SUB NANO RUST  /  WINDOWS CI TEST PROOF', $text, $brush, 36, 24)
  $graphics.DrawString($Name, $strong, $brush, 33, 63)
  $graphics.DrawString("$status  |  Exit $ExitCode  |  GitHub Actions Windows runner", $text, $accent, 36, 113)
  for ($i=0; $i -lt $lines.Count; $i++) {
    $line = [string]$lines[$i]
    if ($line.Length -gt 119) { $line = $line.Substring(0, 116) + '...' }
    $graphics.DrawString($line, $mono, $brush, 36, [single](159 + 29 * $i))
  }
  $graphics.DrawString('Headless proof card rendered from the raw test output. This is not a UI screenshot.', $mono, $brush, 36, [single]($bitmap.Height - 38))
  $bitmap.Save([IO.Path]::GetFullPath($Output), [Drawing.Imaging.ImageFormat]::Png)
} finally {
  $graphics.Dispose(); $bitmap.Dispose(); $brush.Dispose(); $accent.Dispose()
  $strong.Dispose(); $text.Dispose(); $mono.Dispose()
}
