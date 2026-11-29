# Detail Doors

An NGA Labs experiment. Tap a piece of an artwork (a cloud, a hand, a patch of shadow) and step through it into a whole other artwork that looks like that piece.

## How it's built

One GitHub Actions workflow, **Build and publish Detail Doors**, does everything and publishes straight to GitHub Pages. The data is not stored in the repository.

1. **select** picks every work with a primary image in the Gallery's open data, open access or not, except portfolio covers, volumes and technical material (about 113,500 as of November 2026). Works whose images are not open access are marked on the page.
2. **embed** runs as 12 parallel jobs. Each downloads its share of images at up to 600px and, for the whole image and every cell of a 3×3 and a 5×5 grid, computes a CLIP embedding (ViT-B/32, OpenAI weights) and a small colour summary. Each job takes the works whose object id leaves its number when divided by 12, so adding works never moves existing ones between jobs. Every job restores all 12 jobs' cached results, uses what it needs, and saves only its own, so later runs only process new works. A job stops starting new works after 300 minutes; run the workflow again to finish.
3. **assemble** combines the shares and:
   - compresses each embedding from 512 to 128 numbers, and logs how much that changes the top-10 matches;
   - measures how close each work is to everything ("hubness"), so works that match almost anything count for less;
   - labels every piece with its best two words from the Gallery's own keyword list (keywords used at least 40 times, plus a few visual words), using CLIP's text side, and logs how confident those labels are;
   - writes the site to `dist/` (about 600 MB).
4. **deploy** publishes `dist/` to GitHub Pages.

## Setup (once)

- **Settings → Pages → Build and deployment → Source: GitHub Actions.**
- Then **Actions → Build and publish Detail Doors → Run workflow.**

## How matching works in the browser

For the chosen piece, every work is scored by CLIP similarity minus that work's hubness, with colour layout as a lighter second check. A work gets a bonus when the Gallery's catalogue keywords include the word CLIP gave the piece, and a penalty each time it has already been offered in this visit. **Surprising** reorders the best 24 to favour a big change in size, date or medium. At most two doors per artist.

## Files

- `index.html`: the app
- `tools/build_data.py`: `select`, `embed`, `assemble`, or `all` to run everything on one computer
- `.github/workflows/build-data.yml`: the workflow

Running it on your own computer: `pip install pillow numpy torch open_clip_torch`, then `python3 tools/build_data.py all --limit 300` for a trial, and `python3 -m http.server -d dist` to view it.

Images: Courtesy National Gallery of Art, Washington. Many are open access; those that are not are marked and may be protected by copyright. This site is an independent concept not endorsed by the National Gallery of Art.
