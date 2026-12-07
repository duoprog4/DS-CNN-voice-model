#!/usr/bin/env python3
"""Guided prompt banks for recording the "banana bread" dataset.

Interactive:
  python tools/record_prompts.py --bucket own_neg --count 30
  python tools/record_prompts.py --bucket positive --count 20 --pace 3
Cue card:
  python tools/record_prompts.py --bucket near_miss --count 40 --export cue.txt

Run capture_serial.py in another terminal and read the prompts aloud.
"""
import argparse
import random
import sys
import time

DISTANCES = ["about 10 cm from the mic", "about 30 cm from the mic",
             "about 1 m from the mic"]
STYLES = ["normal voice", "quieter", "louder", "faster", "slower",
          "relaxed and slurred (bananabread)", "casual, like talking to a friend"]


def _positive():
    return [f"banana bread  [{style}, {dist}]"
            for dist in DISTANCES for style in STYLES]


_OWN_NEG_BASE = [
    "What time is the meeting tomorrow",
    "Turn off the lights in the living room",
    "I need to call the dentist on Monday",
    "The weather looks great today",
    "Can you pass me the salt",
    "My phone number is five five five oh one two three",
    "Today is the sixth of December twenty twenty six",
    "Remember to buy milk, eggs, rice and cheese",
    "Set a timer for ten minutes",
    "She sells sea shells by the sea shore",
    "One two three four five six seven eight nine ten",
    "My name is on the front of the folder",
    "Let's walk the dog after dinner",
    "The train leaves at a quarter past seven",
    "Please open the window a little",
    "I forgot where I put my keys",
    "How much does this cost",
    "The quick brown fox jumps over the lazy dog",
    "Add apples, oranges and grapes to the list",
    "It's going to rain this weekend",
    "Where did you park the car",
    "I'll have a coffee with no sugar",
    "What's the capital of France",
    "Tuesday the fourteenth of March",
    "Two hundred and fifty dollars",
    "Good morning, how did you sleep",
    "The printer is out of paper again",
    "Play some music in the kitchen",
    "I'm going to bed early tonight",
    "Please send me the report by Friday",
]
_BANANA_SENT = [
    "I bought a banana at the store",
    "The banana is too green to eat",
    "Slice a banana on my cereal",
    "Bananas are on sale this week",
    "She peeled the banana slowly",
    "Put the banana in the fruit bowl",
    "I like my banana a little ripe",
    "A banana has a lot of potassium",
    "The monkey grabbed a banana",
    "We need two bananas for the smoothie",
]
_BREAD_SENT = [
    "Please slice the bread thinly",
    "The bread is still warm from the oven",
    "We are out of bread again",
    "I toasted two slices of bread",
    "Fresh bread smells wonderful",
    "Put the bread in the bag",
    "He baked sourdough bread yesterday",
    "The bread basket is on the table",
    "I prefer whole wheat bread",
    "Buy bread on the way home",
]
_NUMBERS = [" ".join(str(random.Random(i).randint(0, 9)) for _ in range(6))
            for i in range(60)]
_NAMES = ["Alice", "Marcus", "Priya", "Daniel", "Sofia", "Kenji", "Olivia",
          "Mateo", "Hannah", "Omar", "Grace", "Lucas", "Nina", "Victor",
          "Maya", "Ethan", "Chloe", "Rahul", "Zoe", "Samuel"]
_NAME_SENT = [f"Please tell {n} I'll call back at {h} o'clock"
              for n in _NAMES for h in (3, 8)]
_DATES = [f"Meet me on the {d} of {m}"
          for m in ("January", "April", "July", "October", "December")
          for d in ("second", "ninth", "seventeenth", "twenty third")]


def _own_neg():
    return (_OWN_NEG_BASE + _BANANA_SENT + _BREAD_SENT + _NUMBERS
            + _NAME_SENT + _DATES)


def _near_miss():
    base = [
        "banana", "bread", "banana split", "banana peel", "banana smoothie",
        "garlic bread", "bread and butter", "buy some bread", "bandana bread",
        "banana bed", "banana shed", "banana ... bread (pause ~1 s between)",
        "banana br-  (stop halfway)", "-nana bread  (start late)",
        "banana pudding", "banana boat", "brown bread", "banana cake",
        "bread crumbs", "bandana", "banana republic", "bread knife",
        "banana ... (long pause) ... bread", "ba-nan-a  (slow, no bread)",
    ]
    extras = []
    for dist in DISTANCES:
        for word in ("banana", "bread", "banana split", "garlic bread",
                     "bandana bread", "banana bed"):
            extras.append(f"{word}  [{dist}]")
    for style in STYLES[:5]:
        extras.append(f"banana  [{style}]")
        extras.append(f"bread  [{style}]")
    return base + extras + [f"{p} (again)" for p in base]


def _impostor():
    items = [f"banana bread  (take {i})" for i in range(1, 21)]
    items += _BANANA_SENT[:5] + _BREAD_SENT[:5]
    items += _OWN_NEG_BASE[:10] + ["banana", "bread", "banana split",
                                   "garlic bread"]
    return items


BANKS = {
    "positive": _positive,
    "own_neg": _own_neg,
    "near_miss": _near_miss,
    "impostor": _impostor,
}


def build_prompts(bucket, count, seed=None):
    """Return `count` prompts for a bucket (shuffled; repeats if needed)."""
    prompts = list(BANKS[bucket]())
    rng = random.Random(seed)
    rng.shuffle(prompts)
    if count is None or count <= 0:
        return prompts
    out = []
    while len(out) < count:
        out.extend(prompts)
        rng.shuffle(prompts)
    return out[:count]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bucket", choices=sorted(BANKS), required=True)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--pace", type=float, default=0.0,
                    help="auto-advance every N seconds (0 = press Enter)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--export", default=None,
                    help="write a plain-text cue card instead of prompting")
    args = ap.parse_args()

    prompts = build_prompts(args.bucket, args.count, args.seed)
    if args.export:
        with open(args.export, "w", encoding="utf-8") as f:
            for i, p in enumerate(prompts, 1):
                f.write(f"{i:3d}. {p}\n")
        print(f"Wrote {len(prompts)} prompts to {args.export}")
        return

    print(f"{len(prompts)} prompts for '{args.bucket}'. "
          "Pause 1-2 s between phrases. Ctrl+C to stop.\n")
    try:
        for i, p in enumerate(prompts, 1):
            print(f"[{i}/{len(prompts)}]  {p}")
            if args.pace > 0:
                time.sleep(args.pace)
            else:
                input()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
        sys.exit(0)
    print("Done.")


if __name__ == "__main__":
    main()
