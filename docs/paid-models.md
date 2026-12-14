# From the basic free model to a paid video model

`v2w reimagine` ships with a **basic, free, fully local** pipeline. It's good enough to show the idea: a phone
video redrawn as a toy-brick world, with the original audio kept. It is **not** smooth production-quality video.
This page explains why, and how to plug in a paid video model for a much better result.

## What the free model does

| | |
|---|---|
| Models | Stable Diffusion 1.5 + depth ControlNet v1.1 + LCM-LoRA, with Depth Anything V2 Small for depth (≈3.6 GB, downloaded on first run) |
| Method | Redraws **one picture at a time** at 8 frames/s; each frame starts from the previous redrawn frame moved along the camera motion, with colours anchored back to the real frame |
| Speed | About **18 s per frame** on an Apple M1 (float32), so roughly 50 min for a 20 s clip |
| Cost | Free; nothing leaves your computer |

Look and feel, from the sample stills in [`samples/`](../samples):

| Input frame | Free model output |
|---|---|
| ![input](../samples/house-a-input.jpg) | ![output](../samples/house-a-toyworld.jpg) |
| ![input](../samples/house-b-input.jpg) | ![output](../samples/house-b-toyworld.jpg) |

### Known limits of the free model (visible in the samples)

* **Stop-motion, not smooth:** 8 drawings per second, and they change a little from one to the next (flicker).
* **Details wander:** an image model has no memory of a "car", so its colour or shape can change partway through
  (in the samples, the black SUV comes out green in one frame and blue in the other). Colour anchoring slows this drift but can't stop it, especially
  for black, grey or white objects.
* **Inventions:** the model may add things that aren't in the video (red bushes, extra fences).
* **Low resolution:** generated at 640×360 and upscaled 2×.
* **Slow on laptops:** a GPU with CUDA is several times faster than Apple Silicon here.

These are limits of redrawing frames one by one, not bugs. Video models generate the whole clip together, so motion and
objects stay consistent.

## Paid video models that fit

They take a video in and return a restyled video, keeping the layout and motion:

| Service / model | How it restyles | Approx. price* | Notes |
|---|---|---|---|
| **fal.ai: Wan VACE 14B (depth)** | Uses the video's depth to keep the layout, redraws from a text prompt | ~$0.04–0.08 per output second (480p–720p) | Closest to this repo's design; Wan weights are open, so you can also self-host. Each call covers ~5 s, so split longer clips |
| **Runway: Aleph 2.0** | Prompted video editing ("turn this into a toy-brick diorama") | ~$0.28 per second | Likely the best quality; closed model; minimum charge per generation |
| **Kling** (video-to-video features) | Video generation and editing | Varies by version and resolution | Prepaid packages; check current video-to-video support |
| **Luma** (Modify Video) | Video restyling | Sources disagree | Check the official pricing page |

\*Prices are from late-2026 comparison pages and differ between sources. **Check the provider's own pricing page before you
spend anything.** For a 20 s clip, expect roughly $1–2 (fal Wan VACE) to $6 (Runway Aleph) per attempt.

Self-hosting is the other route: the open Wan VACE weights run on a rented GPU (an A100 or H100 class card) for about
the cost of the API, and the repo stays fully open-source. Check the model's licence first.

## How to plug one in

The pipeline is built so that only the "redraw" step changes. Everything around it stays the same:

```
v2w sanitize clip.mov                # 1. strip GPS / device / dates before uploading anywhere
split into ~5 s chunks, 0.5 s overlap # 2. most APIs cap clip length
upload chunk + prompt → poll → download   # 3. the paid model (one HTTP API per provider)
cross-fade the overlaps, join chunks # 4. hides seams between chunks
mux the ORIGINAL audio back          # 5. the APIs return silent or regenerated audio
```

Step 5 is one ffmpeg call. It copies the source's audio stream unchanged (this is what `v2w reimagine` already does):

```bash
ffmpeg -i styled_silent.mp4 -i clip.clean.mov -map 0:v:0 -map 1:a:0 -c:v copy -c:a copy -shortest -map_metadata -1 out.mp4
```

Suggested code shape (in `pipeline/video_style/`): add a `backend` option to `reimagine_video` (`local` by default,
`fal`, `runway`…), with one small module per provider implementing `restyle_chunk(path, prompt) -> path`. The rest of
the pipeline (sanitize, chunk, join, audio) is shared.

### API keys

* Create the account and key yourself on the provider's site, and add a small amount of credit for testing.
* Put the key in an environment variable (for example `export FAL_KEY=...` or `RUNWAY_API_KEY`). **Never commit it.**
  The code should read it from the environment only.
* Test with a **5 s clip** first, so a bad prompt costs cents, not dollars.

### Before uploading footage

* Use footage you filmed yourself or have the rights to. Cropping out a logo doesn't change who owns a video.
* Run `v2w sanitize` first; uploads then carry no location, device or date metadata.
* Read the provider's data terms: how long they keep uploads and whether they train on them.
* Avoid real people's faces unless they agreed. Several jurisdictions regulate altered likenesses, and the EU AI Act
  requires AI-generated video to be labelled.
* Prompts should describe a generic style ("toy brick diorama"), not trademarked brands or characters.

## Sources for the prices above

* [Runway: AI video API pricing per second](https://dev.runway.com/learn/ai-video-api-pricing)
* [fal: Wan VACE 14B depth](https://fal.ai/models/fal-ai/wan-vace-14b/depth) and [Wan VACE long reframe](https://fal.ai/models/fal-ai/wan-vace-apps/long-reframe)
* [apiframe: AI video API pricing in 2026](https://apiframe.ai/blog/ai-video-api-pricing-2026)
* [aibizhub: Runway vs Kling vs Pika vs Luma pricing 2026](https://aibizhub.io/articles/runway-vs-kling-vs-pika-vs-luma/)
* [developersdigest: image and video generation API pricing, Oct 2026](https://www.developersdigest.tech/blog/image-video-generation-api-pricing-2026)
