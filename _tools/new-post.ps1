<#
.SYNOPSIS
  Creates a new Jekyll post in _posts/ with front matter and opens it in VS Code.

.EXAMPLE
  .\_tools\new-post.ps1 -Title "Mein neuer Artikel"
  -> _posts/2026-12-06-mein-neuer-artikel.md
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Title,

    # Optional custom slug (the part of the file name after the date)
    [string]$Slug
)

$ErrorActionPreference = 'Stop'

function ConvertTo-Slug([string]$text) {
    # German umlauts and sharp s (written as char codes so this file stays ASCII)
    $text = $text.ToLowerInvariant()
    $map = @{
        [string][char]0x00E4 = 'ae'; [string][char]0x00F6 = 'oe'; [string][char]0x00FC = 'ue'
        [string][char]0x00DF = 'ss'
    }
    foreach ($k in $map.Keys) { $text = $text.Replace($k, $map[$k]) }

    # Strip remaining accents (e.g. e-acute -> e)
    $normalized = $text.Normalize([Text.NormalizationForm]::FormD)
    $sb = New-Object Text.StringBuilder
    foreach ($c in $normalized.ToCharArray()) {
        if ([Globalization.CharUnicodeInfo]::GetUnicodeCategory($c) -ne 'NonSpacingMark') { [void]$sb.Append($c) }
    }

    $s = $sb.ToString().ToLowerInvariant()
    $s = $s -replace '[^a-z0-9]+', '-'
    return $s.Trim('-')
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$postsDir = Join-Path $repoRoot '_posts'

if (-not $Slug) { $Slug = ConvertTo-Slug $Title } else { $Slug = ConvertTo-Slug $Slug }
if (-not $Slug) { throw "Could not build a file name from the title '$Title'. Pass -Slug." }

$date = Get-Date -Format 'yyyy-MM-dd'
$path = Join-Path $postsDir "$date-$Slug.md"

if (Test-Path $path) { throw "Post already exists: $path" }

$yamlTitle = $Title.Replace('\', '\\').Replace('"', '\"')
$content = @"
---
layout: post
title:  "$yamlTitle"
---

"@

# UTF-8 without BOM (a BOM can break Jekyll's front matter detection)
[IO.File]::WriteAllText($path, $content, (New-Object Text.UTF8Encoding $false))
Write-Host "Created $path"

if (Get-Command code -ErrorAction SilentlyContinue) {
    & code -r $path
}
