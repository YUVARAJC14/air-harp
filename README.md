# Air Harp

A real-time hand-tracking harp. Pinch with both hands to stretch a string in mid-air, then swipe your fingers across the strings to play them. Built with Python, OpenCV and MediaPipe, using only a webcam.

![Air Harp demo](docs/demo.gif)

<!-- Replace docs/demo.gif with your own recording. Add a YouTube link below if you have a version with sound. -->

## What it does

- **Create a string:** pinch thumb and index finger on one hand, then on the other. A string stretches between your fingers.
- **Choose its note:** move your hands to set the length. A shorter string gives a higher note. The note name is shown live.
- **Place it:** release, and the string stays where you left it.
- **Stretch it later:** pinch near either end of a placed string, with either hand, and drag. The string gets longer or shorter and its note follows, while your other hand keeps playing.
- **Play it:** swipe your fingers across the strings, like a guitar or harp. Each string you cross plays its note, ripples with a wave, and throws off small glowing dots. A faster swipe is louder.
- **Play songs:** press `h` for a ready-made 8-string harp tuned from C4, and `s` to switch between pentatonic, major and chromatic scales.

## Controls

| Input | Action |
|---|---|
| Pinch both hands | Create a new string |
| Pinch near a string end, then drag | Lengthen or shorten that string |
| Swipe fingers across a string | Play it |
| `h` | Song-harp preset (8 strings, C4 upward) |
| `s` | Switch scale (pentatonic, major, chromatic) |
| `u` | Undo the last string |
| `c` | Clear all strings |
| `l` | Show or hide the hand dots |
| `e` | Fast-camera mode (helps if FPS is stuck at 15) |
| `q` | Quit |

## Quick start (Windows)

You need **Python 3.12** (3.9 to 3.12 work), a webcam and speakers.

```
git clone https://github.com/YUVARAJC14/air-harp.git
cd air-harp
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Why not a newer Python? `requirements.txt` pins MediaPipe 0.10.21. Newer MediaPipe releases removed the hand-tracking interface this project uses, and 0.10.21 does not support Python 3.13 or newer. Only Windows has been tested.

## How it works

```mermaid
flowchart LR
    A[Webcam thread<br/>keeps latest frame] --> B[Mirror once]
    B --> C[MediaPipe Hands<br/>21 landmarks per hand]
    C --> D[Pinch detection<br/>ratio + hysteresis]
    D --> E[String logic<br/>create, grab, stretch]
    C --> F[Swipe detection<br/>fingertip path crosses string]
    E --> F
    F --> G[Karplus-Strong audio<br/>callback stream]
    E --> H[OpenCV rendering<br/>strings, glow, dots]
    F --> H
    H --> I[Window]
```

**Hand tracking and pinch.** MediaPipe returns 21 landmarks per hand. A pinch is the thumb-tip to index-tip distance divided by the hand's own size (wrist to middle knuckle), so it works at any distance from the camera. Two thresholds (start at 0.28, end at 0.42) stop the pinch from flickering.

**Smoothing without lag.** Pinch points are smoothed more when your hand moves slowly (steady strings) and less when it moves fast (no delay). Tracking runs on a small copy of the frame, and the results are scaled back to the full frame so everything is drawn in one coordinate system.

**Strings and pitch.** A string is a line segment between two pinch points. Its length, as a fraction of the frame width, is mapped to a note in the chosen scale: shorter is higher. The scales cover three octaves, C3 to B5.

**Playing.** Each frame, the path a fingertip travelled since the previous frame is tested against every string with line-segment intersection. This catches fast swipes that jump across a string between frames. Accidental plays are blocked by a minimum swipe speed, a per-string cooldown, and a short guard time after a hand stops pinching. Very large jumps are treated as tracking glitches and ignored.

**Sound.** Notes are synthesized with the Karplus-Strong algorithm (a burst of noise looping through a short averaging delay line) and cached for all 36 notes at startup. A `sounddevice` callback stream mixes up to 16 notes at once, with swipe speed controlling volume.

**Visuals.** OpenCV draws thin strings with small "I" end lines. A plucked string stays straight and bright while thin waves ripple around it and twinkling dots drift nearby. The glow is computed at quarter resolution, and only while something is animating, to keep the frame rate up.

**Frame rate.** The webcam is read on its own thread so the program never waits for the camera. The window shows both the app FPS and the webcam's real FPS, which separates "my code is slow" from "my camera is slow".

## Performance

<!-- Fill these in from the on-screen FPS counter on your own machine, then delete this comment. Do not leave made-up numbers. -->

| Measurement | Result |
|---|---|
| App FPS | [FILL IN] |
| Webcam FPS | [FILL IN] |
| Tested on | [FILL IN: laptop, CPU, webcam, room lighting] |

## Troubleshooting

- **FPS stuck at 15:** the webcam is usually limiting itself in dim light. Light the room, press `e`, or in `main.py` set `CAM_MJPG = False` or `CAM_BACKEND = "msmf"`.
- **`pip install` fails:** check `python --version`. It must be 3.12 or lower.
- **Webcam does not open:** close other apps that use the camera.
- **No sound:** check the default Windows output device.
- **Pinch never triggers:** watch the "pinch ratio" text at the bottom of the window. Pinched fingers should read below 0.28. Adjust `PINCH_ON` and `PINCH_OFF` at the top of `main.py`.

## Challenges I solved

- **A low thump under every note.** The synthesized sound had a constant offset that made a heavy thump and wasted volume. I found it by analysing the spectrum of each generated note and fixed it by centering the initial noise.
- **Pinch that works at any distance.** A fixed pixel threshold broke when I moved closer to or farther from the camera, so the pinch is measured relative to the hand's size.
- **Lag versus jitter.** Heavy smoothing made strings steady but slow. Smoothing that depends on hand speed gave both.
- **Accidental notes.** Hands opening after a pinch, small finger jitter and tracking glitches all triggered false plays, so plucking needs a minimum speed, a cooldown and a guard time.
- **Slow frames.** Waiting for the webcam and blurring the full frame cost frame rate. A camera thread and a small-resolution glow fixed both.

## Limitations and future work

- Pitch comes from string length, not position, so you plan your strings before playing.
- The sound is synthesized, not recorded from a real instrument. Sampled harp or guitar sounds would be more realistic.
- It tracks up to two hands from one webcam and depends on good lighting.
- Only Windows has been tested.
- Not yet done: automated tests for the string and swipe logic, a guided "play this song" mode, and recording and playback.

## Built with

Python, [OpenCV](https://opencv.org/), [MediaPipe](https://developers.google.com/mediapipe), NumPy and [sounddevice](https://python-sounddevice.readthedocs.io/). Plucked-string synthesis follows the Karplus-Strong algorithm (1983). The idea was inspired by a hand-tracking harp video I saw online.

Built by Yuvaraj ([github.com/YUVARAJC14](https://github.com/YUVARAJC14)).
