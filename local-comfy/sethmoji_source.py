#!/usr/bin/env python3
"""Fetch candidate source clips for sethmojis from Tenor: three per meme, for picking by eye.

    python3 sethmoji_source.py            # all
    python3 sethmoji_source.py blink nod  # some

Writes <OUT>/<name>/c<k>.mp4 plus a contact sheet per meme. Tenor's view page carries the clip
as a schema.org contentUrl; the mp4 variant is the one ending in "AAPo".
"""
import json
import os
import re
import subprocess
import sys
import urllib.request

OUT = os.path.expanduser("~/scratch/sethmoji")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
CELL = (200, 150)  # one frame of the contact sheet, in pixels
MEMES = {
    "blink": "blinking guy",
    "nod": "robert redford nod",
    "jim-look": "jim halpert looking at camera",
    "side-eye": "side eye chloe",
    "thats-me": "leonardo dicaprio pointing",
    "nooo": "michael scott no god please no",
    "lost": "confused travolta",
    "cheers": "leonardo dicaprio cheers gatsby",
    # batch 2
    "mind-blown": "tim heidecker mind blown",
    "slow-clap": "citizen kane slow clap",
    "mic-drop": "obama mic drop",
    "its-happening": "ron paul its happening",
    "popcorn": "michael jackson popcorn",
    "salty": "salt bae",
    "thumbs-up": "terminator thumbs up lava",
    "elaine": "elaine dance seinfeld",
    # batch 3
    "ok": "jennifer lawrence ok",
    "van-door": "mitch mcconnell van door",
    # batch 4
    "hotline-bling": "drake hotline bling dance",
    "rickroll": "rick astley never gonna give you up",
    "carlton": "carlton dance",
    "ear-cup": "hulk hogan cant hear you",
    "chest-thump": "matthew mcconaughey chest thump",
    "chefkiss": "chef kiss",
    "chefkiss2": "chefs kiss perfection",
    "pour-one-out": "pour one out homie",
    "pour-one-out2": "pouring one out 40",
    "andy-zoom": "andy dwyer excited zoom",
    "andy-zoom2": "chris pratt excited face parks and rec",
    # squidward: from Giphy YBU0Wrys1Cs4U, fetched by hand
    "thats-bait": "thats bait mad max",
    "yo-dawg": "xzibit yo dawg",
    "yo-dawg2": "xzibit pimp my ride laughing",
    "jack-salute": "jack black salute",
    "top-kek": "top kek old man laughing",
    "hangin": "beetlejuice just hanging around",
    "not-worthy": "we are not worthy wayne",
    "bow": "humble bow",
    "popeye": "popeye kid",
    "best-friends": "did we just become best friends step brothers",
    "best-friends2": "step brothers hug jump celebrate",
    # ron swanson batch
    "ron-smile": "ron swanson smile",
    "ron-trash": "ron swanson throws computer dumpster",
    "ron-eyeroll": "ron swanson eye roll",
    "ron-nope": "ron swanson nope walk away",
    "ron-eat": "ron swanson eating",
    "ron-dance": "ron swanson dancing",
    "celeryman": "celery man dance",
    "celeryman2": "celery man paul rudd",
    # this-reaction-here: point left at the reaction beside it and laugh
    "point-laugh": "pointing and laughing",
    "point-laugh2": "laughing pointing at you",
    "point-laugh3": "man pointing laughing hysterically",
    "point-laugh4": "kevin hart pointing laughing",
    "facepalm": "picard facepalm",
}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def views(query, n=3):
    html = get("https://tenor.com/search/" + query.replace(" ", "-") + "-gifs")
    seen = []
    for m in re.finditer(r'href="(/view/[a-z0-9-]+-\d+)"', html):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen[:n]


def mp4_of(view):
    html = get("https://tenor.com" + view).replace("\\u002F", "/")
    for m in re.finditer(r'"contentUrl":"(https://media[0-9]*\.tenor\.com/[^"]+\.mp4)"', html):
        return m.group(1)
    return None


def sheet(d):
    """Contact sheet <d>/sheet.png: six frames from each candidate, one row per candidate.

    Each frame sits in a cell of one size, so that candidates of different sizes stack.
    """
    rows = []
    for k in range(3):
        src = f"{d}/c{k}.mp4"
        if not os.path.exists(src) or os.path.getsize(src) < 1000:
            continue
        row = f"{d}/row{k}.png"
        if os.path.exists(row):
            os.remove(row)
        cell = f"scale={CELL[0]}:{CELL[1]}:force_original_aspect_ratio=decrease,pad={CELL[0]}:{CELL[1]}:(ow-iw)/2:(oh-ih)/2"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf",
                        f"thumbnail=4,{cell},tile=6x1", "-frames:v", "1", row], check=False)
        if os.path.exists(row):
            rows.append(row)
    if rows:
        args = ["ffmpeg", "-y", "-loglevel", "error"]
        for r in rows:
            args += ["-i", r]
        args += ["-filter_complex", f"vstack=inputs={len(rows)}" if len(rows) > 1 else "null",
                 f"{d}/sheet.png"]
        subprocess.run(args, check=False)


def main(names):
    for name in names:
        d = f"{OUT}/{name}"
        os.makedirs(d, exist_ok=True)
        for k, v in enumerate(views(MEMES[name])):
            url = mp4_of(v)
            if not url:
                continue
            dest = f"{d}/c{k}.mp4"
            subprocess.run(["curl", "-sL", "-m", "30", "-A", UA["User-Agent"], "-o", dest, url], check=False)
            json.dump({"view": v, "url": url}, open(f"{d}/c{k}.json", "w"))
        sheet(d)
        print(name, [os.path.getsize(f"{d}/c{k}.mp4") // 1024 for k in range(3) if os.path.exists(f"{d}/c{k}.mp4")], "KB")


if __name__ == "__main__":
    main(sys.argv[1:] or list(MEMES))
