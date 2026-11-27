# Detail Doors

An NGA Labs experiment. Tap a piece of an artwork (a cloud, a hand, a patch of shadow) and step through it into a whole other artwork that looks like that piece. Sizes come from the Gallery's catalogue, so each door also says how the piece and the new work compare in real size.

Static site for GitHub Pages. No server, no keys.

## First-time setup

1. Upload everything in this folder to a new public repository (for example `detail-doors`).
2. **Settings → Actions → General → Workflow permissions:** choose **Read and write permissions** and save, so the build can commit its data.
3. **Actions → Build Detail Doors data → Run workflow.** It downloads the Gallery's open data and about 5,700 thumbnails, which takes roughly 10–30 minutes. When it finishes, a `data/` folder appears in the repo.
4. **Settings → Pages:** Deploy from a branch, `main`, folder `/ (root)`.

The page shows "Couldn't load the collection data" until step 3 has finished.

## Building the data on your own computer instead

```
pip install pillow numpy
python3 tools/build_data.py --limit 300     # quick trial
python3 tools/build_data.py                 # full build
```

Then commit the `data/` folder. To view it locally, run `python3 -m http.server` in this folder and open http://localhost:8000 (opening index.html directly won't load the data).

## How it works

- `tools/build_data.py` picks all open-access paintings plus a sample of prints, drawings and photographs that have a usable size. For each it downloads the 200px thumbnail and computes a small "looks like" descriptor (a 4×4 grid of colours plus a histogram of edge directions) for the whole image and for every cell of a 3×3 and a 5×5 grid over it.
- A work's physical size is taken from its dimensions text, and only kept if its proportions agree with the image's within about 12%. Otherwise the page makes no size claim for it.
- In the browser, the chosen piece's descriptor is compared with every whole work's. **Closest** shows the nearest matches. **Surprising** takes the nearest 60 and favours ones that differ most in size, date or medium.
- The trail is kept in the page address, so a trail can be bookmarked or shared.

## Files

- `index.html`: the whole app
- `tools/build_data.py`: builds `data/`
- `.github/workflows/build-data.yml`: runs the build on GitHub
- `data/works.json`, `data/whole.bin`, `data/patches-NNN.bin`: generated

Images: Courtesy National Gallery of Art, Washington, open-access collection. Not an official Gallery site.
