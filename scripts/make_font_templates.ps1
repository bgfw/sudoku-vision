# Offline font-template generator for Sudoku Vision (Windows System.Drawing).
# Renders digits 1..9 in common printed fonts, crops each glyph to its tight ink
# bounding box, normalizes it to 40x40 (matching src/vision/digits.rs::normalize),
# and packs each font as a 360x40 grayscale PNG sheet in templates/.

param(
    [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "templates")
)

Add-Type -AssemblyName System.Drawing

$TemplateSize = 40
$CanvasSize = 160
$Threshold = 160

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Fonts = @(
    @{ Slug = "arial_regular";     Family = "Arial";           Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "arial_bold";        Family = "Arial";           Style = [System.Drawing.FontStyle]::Bold },
    @{ Slug = "segoe_ui_regular";  Family = "Segoe UI";        Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "segoe_ui_bold";     Family = "Segoe UI";        Style = [System.Drawing.FontStyle]::Bold },
    @{ Slug = "calibri_regular";   Family = "Calibri";         Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "times_regular";     Family = "Times New Roman"; Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "georgia_regular";   Family = "Georgia";         Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "consolas_regular";  Family = "Consolas";        Style = [System.Drawing.FontStyle]::Regular },
    @{ Slug = "verdana_regular";   Family = "Verdana";         Style = [System.Drawing.FontStyle]::Regular }
)

$StringFormat = [System.Drawing.StringFormat]::GenericTypographic.Clone()
$StringFormat.Alignment = [System.Drawing.StringAlignment]::Center
$StringFormat.LineAlignment = [System.Drawing.StringAlignment]::Center

foreach ($spec in $Fonts) {
    $sheet = New-Object System.Drawing.Bitmap ($TemplateSize * 9), $TemplateSize, ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $sheetGraphics = [System.Drawing.Graphics]::FromImage($sheet)
    $sheetGraphics.Clear([System.Drawing.Color]::White)
    $sheetGraphics.Dispose()

    $font = New-Object System.Drawing.Font $spec.Family, 88, $spec.Style, ([System.Drawing.GraphicsUnit]::Pixel)

    for ($digit = 1; $digit -le 9; $digit++) {
        $canvas = New-Object System.Drawing.Bitmap $CanvasSize, $CanvasSize, ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
        $g = [System.Drawing.Graphics]::FromImage($canvas)
        $g.Clear([System.Drawing.Color]::White)
        $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
        $rect = New-Object System.Drawing.RectangleF 0, 0, $CanvasSize, $CanvasSize
        $g.DrawString($digit.ToString(), $font, [System.Drawing.Brushes]::Black, $rect, $StringFormat)
        $g.Dispose()

        $minX = $CanvasSize
        $minY = $CanvasSize
        $maxX = -1
        $maxY = -1
        for ($y = 0; $y -lt $CanvasSize; $y++) {
            for ($x = 0; $x -lt $CanvasSize; $x++) {
                $px = $canvas.GetPixel($x, $y)
                if ($px.R -lt $Threshold) {
                    if ($x -lt $minX) { $minX = $x }
                    if ($y -lt $minY) { $minY = $y }
                    if ($x -gt $maxX) { $maxX = $x }
                    if ($y -gt $maxY) { $maxY = $y }
                }
            }
        }

        if ($maxX -ge $minX -and $maxY -ge $minY) {
            $w = $maxX - $minX + 1
            $h = $maxY - $minY + 1
            $longest = [Math]::Max($w, $h)
            $scale = [double]$TemplateSize / [double]$longest
            $scaledW = [Math]::Max(1, [int][Math]::Round($w * $scale))
            $scaledH = [Math]::Max(1, [int][Math]::Round($h * $scale))
            $offsetX = [int][Math]::Floor(($TemplateSize - $scaledW) / 2)
            $offsetY = [int][Math]::Floor(($TemplateSize - $scaledH) / 2)
            $tileOffset = ($digit - 1) * $TemplateSize

            for ($ty = 0; $ty -lt $scaledH; $ty++) {
                for ($tx = 0; $tx -lt $scaledW; $tx++) {
                    $sx = [Math]::Min($w - 1, [int][Math]::Floor(($tx + 0.5) / $scale))
                    $sy = [Math]::Min($h - 1, [int][Math]::Floor(($ty + 0.5) / $scale))
                    $px = $canvas.GetPixel($minX + $sx, $minY + $sy)
                    if ($px.R -lt $Threshold) {
                        $dx = $tileOffset + $tx + $offsetX
                        $dy = $ty + $offsetY
                        if ($dx -ge 0 -and $dx -lt ($TemplateSize * 9) -and $dy -ge 0 -and $dy -lt $TemplateSize) {
                            $sheet.SetPixel($dx, $dy, [System.Drawing.Color]::Black)
                        }
                    }
                }
            }
        }

        $canvas.Dispose()
    }

    $font.Dispose()
    $outPath = Join-Path $OutDir ($spec.Slug + ".png")
    $sheet.Save($outPath, [System.Drawing.Imaging.ImageFormat]::Png)
    $sheet.Dispose()
    Write-Output "Generated $outPath"
}
