# Poster generation

Topic plus age group becomes an image. The only feature that spends
money, and the only one that needs the network.

## Sub-features

- Expand a topic into a display-tuned prompt with Groq
  (`create_enhanced_educational_prompt`).
- Three age bands, `0-6`, `7-12` and `13-16`, each with its own
  complexity, wording and visual style.
- Four image backends: `flux` and `stable-diffusion` on HuggingFace,
  `flux-replicate` on Replicate, `openai` for DALL-E 3.
- Reject an unsupported age group or model before calling anything.
- Write four files per poster into `app/generated/`: `.png`, `.bin`,
  `.xbm` and `.json`.

## How to get to it (user POV)

Open `/`, type a topic such as "Photosynthesis", pick an age group and a
model, click "Generate Educational Poster". The page shows a spinner,
then the preview, the detail panel and the download links. The model
dropdown labels each option FREE, PAID or EXPENSIVE before the click.

## Driving it

Validation needs no keys and is worth driving on every change:

```bash
curl -s -X POST localhost:8010/generate-poster \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Photosynthesis","age_group":"40-50"}'
# 400, detail names the supported age groups

curl -s -X POST localhost:8010/generate-poster \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Photosynthesis","model":"midjourney"}'
# 400, detail names the supported models

curl -s -X POST localhost:8010/generate-poster \
  -H 'Content-Type: application/json' -d '{"topic":""}'
# 422 from pydantic, topic has min_length=1
```

A real generation needs live keys and the operator's go-ahead:

```bash
export GROQ_API_KEY=... HUGGINGFACE_API_TOKEN=...
curl -s -X POST localhost:8010/generate-poster \
  -H 'Content-Type: application/json' \
  -d '{"topic":"Water cycle","age_group":"7-12","model":"flux"}'
```

Keep the returned `image_id` and follow it through device delivery.

## Gotchas

- **A Groq failure is silent.** `create_enhanced_educational_prompt`
  catches every exception and returns a generic fallback prompt, so a
  bad key, a rate limit or a retired model still produces a poster. It
  is just a worse one. Check the log for `Groq API error` before
  concluding the prompt engineering works.
- The Groq model is pinned to `llama-3.1-70b-versatile` in
  `app/utils.py` and `app/main.py`. If Groq has retired it, every
  request takes the fallback path above.
- The HuggingFace calls use `api-inference.huggingface.co`. If that host
  has moved, `generate_with_flux_schnell_free` raises a 500 rather than
  falling back to `stable-diffusion`; there is no automatic chaining
  between the two free models despite what older notes claim.
- `flux` retries three times with 20 second sleeps while the model
  loads, so a cold start can take a minute before anything is returned.
- `flux-replicate` and `openai` return 400 when their key is unset,
  which is a configuration problem, not a bad request from the user.
- Nothing cleans `app/generated/`. It grows forever.
- There is no authentication. Anyone who can reach the port can spend
  the credits.
