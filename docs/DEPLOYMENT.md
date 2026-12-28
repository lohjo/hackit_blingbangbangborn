# Deployment

What it costs to run NeuPoster, and the cheapest places that actually
fit it.

Prices and limits below were read from the official pages on
2026-12-28 and are linked. They change. Every figure derived by
arithmetic rather than read from a page is labelled an estimate.

## What the app needs from a host

Measured on a Windows machine with Python 3.13 and the pinned
requirements, so treat the timings as directional rather than exact.

| Requirement | Measured | Why it constrains the choice |
| --- | --- | --- |
| Memory | 89 MB RSS after import, 95 MB peak during a conversion | 512 MB is enough |
| Cold start | 8.7 s to import the app | every scale-to-zero wake costs a user this |
| CPU per poster | 98 ms to convert 1024x1024 to a 1024-byte frame | negligible next to the model call |
| Request duration | up to about 70 s | `generate_with_flux_schnell_free` retries three times with 20 s sleeps while the model loads |
| Filesystem | writable, not durable | posters land in `app/generated/` and nothing cleans them up |
| Process model | exactly one | `pending_image_id` is a module global, so a second instance has its own queue |

The last row rules out every serverless host. A device that posts to
`/send_to_esp32` and then polls `/check_update` must reach the same
process both times.

## What this repository defines

- `Dockerfile`: `python:3.13-slim`, non-root, listens on `$PORT` and
  defaults to 8080. Works unchanged on Cloud Run, Render and Fly.
- `.dockerignore`: keeps tests, docs, the venv and `.env` out of the
  image.
- `requirements.txt`: the runtime set.

There is no `cloudbuild.yaml`, no `app.yaml` and no Terraform. Any
Cloud Build trigger is configured in Google Cloud, not here.

## The current setup

Reported by the repository owner, not checked from here: a push to
`main` triggers Cloud Build in project `hackit-blingbang-9456`, and
billing is disabled on that project.

Inference, worth confirming before relying on it: before this branch the
repository had no Dockerfile, no `cloudbuild.yaml` and no
`requirements.txt`, and `app/main.py` declared no ASGI application, so
that trigger cannot have produced a running service. Whatever is
deployed, if anything, does not come from this code.

With billing disabled the trigger cannot bill anything today. Leaving it
enabled is still a live deploy path, so decide deliberately rather than
by default.

## Option A, free: Render

[render.com/docs/free](https://render.com/docs/free)

The only free tier the app genuinely fits. One long-lived process, a
writable ephemeral disk, 0.1 CPU and 512 MB, 750 instance-hours per
month, which covers one service running continuously.

The cost is latency. The service sleeps after 15 minutes idle and takes
about a minute to wake, and 0.1 CPU will stretch the 98 ms conversion
and the 8.7 s import considerably. For a classroom display polled by a
device this is usually fine. For a live demo it is not.

Steps:

1. Push this branch. Render reads the `Dockerfile` at the repository
   root.
2. New, Web Service, connect the repository, instance type Free.
3. Runtime Docker. Leave the build and start commands empty; the
   Dockerfile sets them.
4. Environment, add `GROQ_API_KEY` and `HUGGINGFACE_API_TOKEN`. Without
   both, `app/config.py` raises at import and the service never starts.
5. Deploy, then check `https://<service>.onrender.com/api/test-esp32`.

Free Render services have no persistent disk, so generated posters are
lost on every restart. That matches how the app treats them already.

## Option B: Google Cloud Run, tuned

[cloud.google.com/run/pricing](https://cloud.google.com/run/pricing)

Faster than Render and still free at this volume, but it needs billing
enabled on the project, which is a decision the owner has to make.

Deploy from the repository root:

```bash
gcloud run deploy neuposter \
  --source . \
  --region us-central1 \
  --min-instances=0 \
  --max-instances=1 \
  --cpu=1 \
  --memory=512Mi \
  --concurrency=10 \
  --timeout=300 \
  --no-allow-unauthenticated \
  --set-env-vars "GROQ_API_KEY=...,HUGGINGFACE_API_TOKEN=..."
```

Why each flag:

- `--min-instances=0` is the whole saving. An idle minimum instance is
  billed at $0.0000025 per vCPU-second and per GiB-second, which is
  roughly $10 a month for one idle 1 vCPU / 512 MiB instance before the
  free tier (estimate, arithmetic on the list price). At zero you pay
  for requests only, at the cost of the cold start measured above.
- `--max-instances=1` is correctness, not thrift. The pending-poster
  queue and the generated files live inside one process. A second
  instance would answer `/check_update` with its own empty queue.
- `--memory=512Mi` against a measured 95 MB peak. Posters are written
  to the container filesystem, which on Cloud Run is backed by memory,
  so the remaining headroom is the real cap on how many posters
  accumulate before a restart. A 1024x1024 PNG is typically over 1 MB,
  so expect a few hundred (estimate).
- `--concurrency=10` because a generation holds its request for tens of
  seconds. The default of 80 would queue them all behind one vCPU.
  Tune against observed latency.
- `--no-allow-unauthenticated` because the app has no authentication of
  its own and `/generate-poster` spends your API credits. If the ESP32
  cannot present a token, put the service behind a load balancer with
  an allowlist instead of opening it.

Request-based billing is the default and gives the larger free
allowance per
[the pricing page](https://cloud.google.com/run/pricing): 180,000
vCPU-seconds, 360,000 GiB-seconds and 2,000,000 requests a month, in
us-central1. At 1 vCPU, a 20 second generation is 20 vCPU-seconds, so
the free tier covers roughly 9,000 generations a month (estimate,
arithmetic on those figures). vCPU-seconds bind long before memory or
request count.

Also set an Artifact Registry cleanup policy. The always-free
allowance is 0.5 GB
([free tier](https://docs.cloud.google.com/free/docs/free-cloud-features)),
and a `python:3.13-slim` image with these dependencies will use a large
fraction of that per version, so a handful of deploys will exceed it.
Keep the most recent two or three tags and delete the rest.

If a Cloud Build trigger stays enabled, point it at this `Dockerfile`
and give it a cleanup policy too. Cloud Build's free allowance is 2,500
build-minutes a month on `e2-standard-2`.

## Hosts that do not fit

| Host | Blocker |
| --- | --- |
| Vercel Hobby | Serverless. No shared filesystem or process memory between invocations, so `/send_to_esp32` and `/check_update` land on different instances and the queue never resolves. [Hobby terms have historically excluded commercial use](https://vercel.com/docs/plans/hobby); check before relying on it. |
| Cloudflare Workers | [10 ms CPU per request on the free plan](https://developers.cloudflare.com/workers/platform/pricing/), against a 98 ms conversion, and Pillow and numpy are not available. |
| Cloudflare Pages, GitHub Pages | Static hosting. There is no server to run FastAPI. |
| Hugging Face Spaces | [Docker and Gradio Spaces need a PRO or Team plan](https://huggingface.co/docs/hub/spaces-overview); only Static Spaces are free. |
| Supabase | A database, not an application host. Nothing here needs one. |

## Speed and cost wins, with the check that would confirm each

Applied in this branch:

| Change | Effect | Confirm with |
| --- | --- | --- |
| `Cache-Control: public, max-age=31536000, immutable` on `/poster/{id}` and its preview | poster bytes are fetched once per client, cutting egress | `curl -s -D - -o /dev/null http://localhost:8000/poster/<id>` (`curl -I` returns 405: these routes declare GET only) |
| `.dockerignore` excluding tests, docs, venv and `.env` | smaller build context and image, and no `.env` baked in | `docker build` and compare `docker image ls` before and after |
| `python:3.13-slim` rather than the full image | smaller image, faster pulls | same |

Considered and deliberately not done:

| Change | Measured benefit | Why not |
| --- | --- | --- |
| Lazy-import `openai` and `replicate` inside the two paid code paths | 4.0 s and 1.7 s of import time each, measured standalone on this machine | The cold start is dominated by `fastapi` and `groq`, which every request needs, and a generation already takes tens of seconds. Not worth editing a file the owner has in flight. |
| Replace the Python bit-packing loop with `numpy.packbits(..., bitorder="little")` | 74 ms of the 98 ms conversion | 74 ms against a multi-second model call. Optimising it would be measuring the wrong thing. |
| A multi-stage Dockerfile | unmeasured | Every dependency ships a manylinux wheel, so there is nothing to build and nothing for a second stage to discard. |

Not measured here, because this machine has no Docker: the built image
size. To get it, run `docker build -t neuposter .` then
`docker image ls neuposter`.

The only number that will move a bill at this scale is
`--min-instances`. Everything else is noise against the cost of the
image model.
