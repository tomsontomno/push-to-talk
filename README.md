# PushToTalk

Press a key, speak, press it again — the text is on your clipboard.

Press it *twice* and speak a question instead, and the answer is on your
clipboard. Same recording, same transcription, different last step.

Built for Linux desktops, and specifically for Wayland, where an application is
not normally allowed to see a keypress meant for another window.

```
Ctrl+Shift+Z        dictate  →  transcript on the clipboard
Ctrl+Shift+Z twice  ask      →  answer on the clipboard
```

One shortcut, not two. A second global combination has to be memorable, must not
collide with anything in any application, and on a letter key does not even sit
in the same place on a German and a US layout. So Ask mode is a double press of
the same key: press twice quickly and the recording you already started becomes
a question instead. The recording is never interrupted, so nothing you said is
lost.

That cannot be confused with cancelling an accidental start, because the two
happen on different timescales — a deliberate double tap lands inside 450 ms,
while noticing your own mistake takes the better part of a second.

## Why it works under Wayland

Wayland deliberately prevents one client from observing another's input. That is
the right decision for a display server and an inconvenience for a dictation
tool, and it is why the usual global-hotkey libraries silently do nothing on
GNOME.

PushToTalk reads key events straight from the kernel's evdev devices, which needs
membership of the `input` group and no cooperation from the compositor. The
overlay is the one part that needs X11 — an always-on-top, click-through
notification window relies on window-manager hints Mutter does not expose to
Wayland clients — so it runs through XWayland. Everything else is
display-server agnostic.

## Install

```bash
sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-ayatanaappindicator3-0.1 \
                 ffmpeg xclip wl-clipboard

sudo usermod -aG input $USER      # then log out and back in

pip install -e .
pushtotalk install                # desktop entry + start with your session
pushtotalk doctor                 # confirm everything it depends on
```

`doctor` checks the input group, the microphone, the clipboard, the encoder, the
tray, both shortcuts and every credential — and prints the exact command to fix
whatever is missing. Run it first whenever something misbehaves.

### Credentials

Secrets live in `~/.config/pushtotalk/.env`; every other setting is in the
settings window. Copy [`.env.example`](.env.example) and fill in what you need:

| Key | For |
| --- | --- |
| `GOOGLE_CLOUD_PROJECT`, `GOOGLE_APPLICATION_CREDENTIALS` | Speech-to-text. Required. |
| `DEEPGRAM_API_KEY` | Fallback provider, so a Google outage costs a second rather than the recording. Optional. |
| `GEMINI_API_KEY` | Ask mode. Optional. |

## What it does with your audio

A 63-second recording measured end to end on a laptop, while that laptop was at
load 32 with its cores throttled to 600 MHz:

```
recorded          63.1 s
after trimming    37.4 s     25.7 s of silence removed
uploaded          24.9 s     at 1.5x, one chunk  (billed 25 s)
────────────────────────
prepare            0.8 s     load, trim, split, encode
transcribe         2.7 s
total              3.5 s     97 words on the clipboard
```

The pipeline, and why each step is in that order:

1. **Capture** to disk continuously. The WAV is appended to and its header
   patched after each `fsync`, so the file is valid and playable at every
   instant and a crash costs at most one flush interval — not the recording.
2. **Trim silence**, before anything downstream is priced in seconds of audio.
   Detection runs on a 300–3400 Hz band-passed copy, so fan noise and rumble
   are mostly out of the way before a threshold is applied, and the noise floor
   is a percentile rather than a mean so one door slam does not redefine the
   room. **When speech does not clearly stand above the background, nothing is
   trimmed at all** — keeping a second of silence costs a fraction of a cent,
   clipping a word costs you the sentence.
3. **Split, then speed up.** Splitting first means N independent stretches that
   run concurrently rather than one long serial one, and boundaries are placed
   at the quietest point near the target so no word is cut in half.
4. **Stretch and encode in one ffmpeg pass**, straight from memory to FLAC.
   Measured at roughly 4× faster than Rubber Band, with no second copy of your
   audio on disk.
5. **Upload chunk by chunk as each is encoded**, so chunk 0 is already being
   transcribed while chunk 3 is still being encoded. Wall-clock is the slowest
   single chunk, not the sum of the stages.

### What the provider actually bills

Worth measuring rather than assuming. Google Speech-to-Text v2 reports what it
charged in `total_billed_duration`, and for `chirp_3` that is a **one-second
grid**, rounded up: 3.4 s bills as 4 s, 15.6 s as 16 s, 30.5 s as 31 s.

Pricing is *quoted* per minute and Google's older v1 and enhanced models did bill
in 15-second increments, which is where the "billed per minute" belief comes
from — but not here. This app therefore has no billing-boundary trickery in it:
there is no boundary to dodge, and **silence trimming is where the saving
actually is**.

One hard limit does matter: the synchronous recognize endpoint refuses audio
longer than 60 seconds, so `chunk_max_seconds` is capped below that. A larger
value would not merely be slower — every chunk would fail.

### How fast the audio can safely be played

Also worth measuring rather than assuming. Six real recordings were transcribed
at each speed and every reading compared against the 1.0× one — word error rate,
mean across recordings, worst single recording in brackets:

| speed | word error rate | |
| --- | --- | --- |
| 1.33× | 2.6% (5.0%) | free |
| 1.50× | 2.8% (6.9%) | free |
| 1.75× | 4.5% (8.4%) | starting to cost |
| 2.00× | 10.2% (19.8%) | four times the error of 1.5× |
| 2.50× | 17.3% (27.6%) | unusable on harder audio |
| 3.00× | 71% (95%) | the model gives up |

So the default is **1.5×** — a third off the audio, upload time and cost for no
measurable accuracy loss — and **2.0× is the ceiling**, because past it the
failure is not a trade-off but a cliff. The same comparison found ffmpeg's WSOLA
*more* accurate than Rubber Band at every speed tried (18.4% vs 12.6% at 2×),
so the default backend is the better one on accuracy as well as speed.

## Guards

- **Misclick discard.** Stop within the first 7.9 seconds and the recording is
  deleted outright, as if it never happened — no file, no upload, no archive
  entry. 7.9 rather than a round 8 because the overlay counts whole seconds: by
  the time it reads "8" you are past the threshold and the recording is kept.
- **Silent-microphone warning.** Complete silence for a few seconds while
  recording and the overlay starts flashing. The recording continues either way.
- **Live input level** in the overlay while recording — a bar that moves when you
  speak, which is the quickest proof the microphone is working.
- **Dead-air skip.** A recording that holds nothing but room tone is not
  uploaded. The test is deliberately narrow: audio that is merely *hard* to hear
  is always kept.
- **"Nothing said".** When every provider answers and none of them heard words,
  that is not a failure worth a paragraph — the overlay says two words instead of
  listing each provider's diagnostic. Messages are bounded to two lines and the
  pill is clamped to the work area, so nothing can push it off screen.
- **Repetition-loop guard.** Speech models occasionally fall into a decoding loop
  and return the same short phrase hundreds of times; that is detected and
  collapsed rather than pasted.
- **Recording ceiling.** A hard limit in minutes, so a hotkey pressed by accident
  cannot fill the disk.

## Your recordings are yours

Nothing is deleted on a schedule you did not ask for. Retention is **off** by
default, and even switched on, a recording has to clear every one of these
before it is a candidate:

- it matches the exact filename pattern this app writes, in the configured
  folder, and is a real file rather than a symlink;
- **it has an archived transcript**, so the words are not lost with the audio;
- it is not among the newest few, which "re-transcribe last recording" needs;
- it is genuinely past the age or size limit.

Every rule is re-checked at deletion time, not trusted from when the plan was
made — the planning pass is fast because it scans the archive once, but what it
decided is never taken on trust when a file is actually removed. Settings ▸ Storage shows what is stored and previews exactly what a
clean-up would remove before you agree to it.

Transcripts are archived as one JSON document per recording plus an append-only
`index.jsonl` you can grep across the whole history:

```bash
pushtotalk history -n 20
grep -i "invoice" ~/.pushtotalk/transcripts/index.jsonl
```

Every transcript also carries a `stats` block — durations, chunk count,
provider, timings and words per minute — because the pipeline measured all of it
anyway. That makes the archive a dataset rather than just a log:

```bash
pushtotalk stats

# or query it directly
jq -s 'map(.stats.words_per_minute_speaking) | add/length' \
    ~/.pushtotalk/transcripts/*/*/*.json
```

## When a provider is having a bad day

Three consecutive Google failures and Deepgram becomes the primary provider for
half an hour, instead of paying Google's timeout on every chunk of every
recording. The tray's resting icon changes to a dark outlined microphone so the
mode is visible without opening a menu, and it switches back on its own — either
when the window expires or the first time Google answers again.

An empty result never counts as a failure. If nobody spoke, both providers
correctly return nothing, and a few misfired hotkeys must not flip the app into
fallback mode.

## Ask mode

The second shortcut records exactly the same way, then sends the transcript to
Gemini and puts the answer on your clipboard (and in a window, if you want it).
Flash Lite answers a spoken question in about a second for roughly $0.00004 —
around 25,000 questions per dollar — which is what makes it reasonable to reach
for dozens of times a day.

Answers are deliberately short — one to three sentences, plain prose, no bullet
lists or markdown, because the text goes straight into whatever you are typing
in. A spoken question wants an answer, not a briefing. The system prompt is
editable in Settings ▸ Ask if you want it otherwise.

### Keep talking

The obvious next thing to do with an answer is to ask about it, so the window
stays open and takes follow-ups — typed into the box at the bottom, or spoken
with the same shortcut that started it. Each follow-up carries the earlier turns
back to the model, so "and in Python?" is a question it can actually answer:

```
You: Wie viele Zeitzonen hat Frankreich?
AI:  Frankreich hat mit seinen Überseegebieten zwölf Zeitzonen …

You: Und Russland?
AI:  Russland hat elf Zeitzonen.
```

A spoken question continues the open conversation for five minutes after the
last answer; after that the same shortcut starts a fresh one, so a window left
open overnight cannot silently thread tomorrow's unrelated question into
yesterday's chat. Escape clears a half-typed follow-up before it closes the
window, so one keypress too many never throws away what you were writing.

**Copy chat** puts the whole exchange on the clipboard as the plain text above.
And once an exchange has a second turn it is a conversation rather than an
answer, so it is also written as its own document — rewritten in full after every
turn, outside the per-recording tree, with the same readable text inside it:

```bash
ls ~/.pushtotalk/conversations
jq -r .transcript ~/.pushtotalk/conversations/chat_*.json
```

Single answers are still archived per recording exactly as before.

## Commands

```
pushtotalk              start it (same as `run`)
pushtotalk doctor       check everything it depends on
pushtotalk install      desktop entry + systemd user service
pushtotalk uninstall    remove both, leaving your data alone
pushtotalk history      print recent transcripts
pushtotalk stats        how much you have dictated, and how fast you talk
pushtotalk paths        where settings, logs and recordings live
pushtotalk run --replace   take over from a running instance
```

## Where things live

| | |
| --- | --- |
| Settings | `~/.config/pushtotalk/settings.json` |
| Secrets | `~/.config/pushtotalk/.env` |
| Log | `~/.local/state/pushtotalk/pushtotalk.log` |
| Recordings | `~/.pushtotalk/recordings` |
| Transcripts | `~/.pushtotalk/transcripts` |
| Ask conversations | `~/.pushtotalk/conversations` |

Recordings and transcripts stay at their pre-2.0 location when it already
exists — an upgrade will not relocate gigabytes of irreplaceable audio. Fresh
installs use `~/.local/share/pushtotalk`.

## Development

```bash
pip install -e ".[dev]"
python -m pytest        # 293 tests
ruff check pushtotalk tests
```

Tests run against a throwaway XDG root and never read or write the real
configuration or recordings.

## Licence

MIT — see [LICENSE](LICENSE).
