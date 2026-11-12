# Film: God's Coming From the East

A film of the lesson EA Step 5-10, 3 minutes 14 seconds, 1920 x 1080, with its own score.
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

Four passages come from the truth books in the Drive library (`Church/Truth Book/AI Library`),
each shown with its book and chapter:

| On screen | Source |
| --- | --- |
| Eze 43:2, "the glory of the God of Israel coming from the east" | *The Mystery of God and the Spring of the Water of Life*, ch. 33, p. 212 |
| "In the original Greek text . . . ascending from the rising of the sun." | *The Last Plagues and the Seal of God*, ch. 15, p. 68 |
| Mt 24:27 and "This verse testifies that the truth is to come from the east in the last days." | *The Mystery of God and the Spring of the Water of Life*, ch. 16, pp. 115-117 |
| Closing card: "the gospel [lightning] the light of life will come from the east, Korea . . ." | same book, ch. 16, p. 116 |

They sit in Sections 1 and 2 and on the closing card. Section 4 and the conclusion stay as the
lesson has them, with no added verse. All four were compared word for word with the searchable PDFs
of the books on 2026-11-11.

To change any wording, edit the `CUES` list near the top of `from_the_east.py`.

## What is in the folder

| Path | What it is |
| --- | --- |
| `from_the_east.py` | The whole film: pictures, words and music. |
| `assets/fonts/` | EB Garamond, the typeface (open license, `OFL.txt`). |
| `assets/map/land_8192.png` | Coastlines of the Earth, made from Natural Earth (public domain). |
| `tools/make_land_mask.py` | Rebuilds the coastline file from Natural Earth data. |
| `out/` | Renders land here. Not kept in git. |

## The finished film

The finished files are in Google Drive, in `Church/Media Production/God's Coming From the East/`:

- `Gods Coming From the East - final cut (HD).mp4`: 1080p, 116 MB, for posting.
- `Gods Coming From the East - final cut (phone).mp4`: 720p, 23 MB, for messages.
- `Gods Coming From the East - final cut (master).mp4`: 1080p at the highest quality, 434 MB.
- `Gods Coming From the East - title picture.jpg`: a still with the title, for a thumbnail.

They were rendered in the cloud on 2026-11-11 from this branch. The sound in these copies is
1.6 dB quieter than the raw render so its loudest peaks stay clean.

## Rendering

The full film is rendered in the cloud by the GitHub workflow "Render film (manual)". It never
runs by itself. Start it from the Actions tab, or change `film/.render-request` and push. The
finished video, a smaller web copy and a title picture arrive as a download on the run's page
(about 85 minutes).

On a computer, with Python 3 (numpy and Pillow) and ffmpeg:

```sh
python3 film/from_the_east.py --still 31.5              # one frame, quick
python3 film/from_the_east.py --scale 0.25 --fps 10     # small preview of the whole film
python3 film/from_the_east.py                           # full film, about 85 minutes of processor time
```

## Checked and not checked

- Pictures: checked frame by frame as stills.
- Sound: written from music theory and checked by measurement (loudness, balance), not by ear.
  Listen to it before sharing.
- This is one member's study film. It is not an official production of the Church of God and
  carries no church logo.
