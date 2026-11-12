# Film: God's Coming From the East

A film of the lesson EA Step 5-10, about 2 minutes 46 seconds, 1920 x 1080, with its own score.
One program, `from_the_east.py`, computes every picture and every sound. There is no camera,
no footage, no image generator and no recorded audio.

## Where the words come from

Every line on screen is taken from
`EA Step 5-10 - God's Coming From the East - Study Edition.md` in this repo:

- Verses are quoted as the lesson prints them. A verse that is cut short ends with ". . .".
- The explanations between verses are the lesson's own sentences, shortened.
- The order is the lesson's chain: the east, the Second Coming Jesus, a man from a far-off land,
  Korea, Christ Ahnsahnghong. The same five steps light up along the bottom of the frame.
- The teaching cautions in the study edition are kept: the angel in Rev 7:2 is not called Jesus,
  the four winds are the final disaster still ahead, the map only says Korea is east of Patmos and
  Israel (no latitudes or distances), the word is "comes" and not "born", and the conclusion
  quotes no verse and ends with both calls: receive, then proclaim.

To change any wording, edit the `CUES` list near the top of `from_the_east.py`.

## What is in the folder

| Path | What it is |
| --- | --- |
| `from_the_east.py` | The whole film: pictures, words and music. |
| `assets/fonts/` | EB Garamond, the typeface (open license, `OFL.txt`). |
| `assets/map/land_8192.png` | Coastlines of the Earth, made from Natural Earth (public domain). |
| `tools/make_land_mask.py` | Rebuilds the coastline file from Natural Earth data. |
| `out/` | Renders land here. Not kept in git. |

## Rendering

The full film is rendered in the cloud by the GitHub workflow "Render film (manual)". It never
runs by itself. Start it from the Actions tab, or change `film/.render-request` and push. The
finished video, a smaller web copy and a title picture arrive as a download on the run's page.

On a computer, with Python 3 (numpy and Pillow) and ffmpeg:

```sh
python3 film/from_the_east.py --still 31.5              # one frame, quick
python3 film/from_the_east.py --scale 0.25 --fps 10     # small preview of the whole film
python3 film/from_the_east.py                           # full film, about an hour of processor time
```

## Checked and not checked

- Pictures: checked frame by frame as stills.
- Sound: written from music theory and checked by measurement (loudness, balance), not by ear.
  Listen to it before sharing.
- This is one member's study film. It is not an official production of the Church of God and
  carries no church logo.
