# Manga Panel Slicer

Manga Panel Slicer detects panels in manga, manhwa, and comic page images and exports them as individual PNGs. The desktop editor lets you correct outlines and panel order before exporting.

## Install on Windows

Install Python 3.10 or later with Tkinter. Open PowerShell in this folder and run:

```powershell
py -m pip install -r requirements.txt
```

## Use the desktop editor

```powershell
py manga_slicer_v2.py
```

1. Click **Open chapter folder** or **Choose image files**.
2. Review the detected panel outlines and order. Adjust the outlines or reorder panels as needed.
3. Export the panels as PNGs.

## Process a folder from the command line

```powershell
py manga_slicer_v2.py --batch "C:\path\to\pages" --out "C:\path\to\output"
```

The script creates a timestamped `Panels_...` folder inside the output folder. If a page fails during batch processing, check `Review.txt` in that folder.

## Detection limitations

The detector uses page gutters and frame edges as cues. Review pages with unusual layouts, overlapping artwork, or dialogue that crosses panel borders. It uses right-to-left ordering within rows. Leave the numbered-page presets off for your own pages. They were drawn for specific test images.
