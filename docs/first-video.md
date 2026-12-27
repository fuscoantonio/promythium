# Your first video

From nothing to a video you can search, on one machine: the service, an engine
and an agent, run by [`compose.yaml`](../compose.yaml). Data stays on this
machine, in SQLite and plain files.

## What you need

- Linux, or Windows with WSL 2, and Docker with Compose 2.24 or newer.
- An NVIDIA GPU, with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  on Linux (Docker Desktop has it).
- About 12 GB of GPU memory free, and 25 GB of disk for the images and the
  models, besides your videos.
- A Hugging Face account. Some of the models ask you to accept their terms: do
  so, signed in, on the page of
  [speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1),
  [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) and
  [embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m),
  then make a [token](https://huggingface.co/settings/tokens) with read access.

## Start it

```bash
git clone https://github.com/fuscoantonio/promythium.git && cd promythium
cp .env.example .env
for name in PROMYTHIUM_ADMIN_TOKEN PROMYTHIUM_DISPATCH_TOKEN ENGINE_TOKEN; do
  echo "$name=$(openssl rand -hex 24)" >> .env
done
```

Put the Hugging Face token in `.env`, after `HF_TOKEN=`, then:

```bash
docker compose up -d --build
```

The first build takes about a quarter of an hour, nearly all of it the engine's.

## Give it a video

1. Open <http://localhost:8000/console> and paste the admin token, the
   `PROMYTHIUM_ADMIN_TOKEN` line of `.env`.
2. Make a workspace.
3. In **Content**, choose a file and upload it, or paste a YouTube link.
4. Select it in the list and ask for processing.

The first video also downloads the models, about 5 GB. After that, on an
RTX 5070 Ti, a half-hour episode takes about four minutes. Its state in **Content**
goes from *processing* to *processed*, and `docker compose logs -f service agent`
says what is running.

## Search it

It is searchable as soon as it is processed. Search is part of the API; a
workspace is readable without a token until you
[make it private](api.md#workspaces):

```bash
curl -G localhost:8000/api/WORKSPACE/search \
  --data-urlencode "q=a woman confesses to protect her husband"
```

Each result has the lines, who says them and the second they start at. This is
search by meaning; `mode=words` and `mode=exact` look for the words themselves.
Search by meaning needs the engine running, the other two do not.

## Name who is in it

**Review** in the console lists the voices and faces found, across all your
videos, the most heard first. Listen to one, write a name, and it is applied
everywhere that voice or face appears, including videos added later. Search
results, transcripts and people carry the names from then on.

If an old or noisy recording comes back with several people as one voice, set
`ENGINE_DIARIZATION_CLUSTERING_THRESHOLD: "0.55"` in the engine's `environment`:
lower keeps more voices apart. Then run `docker compose up -d` and
[redo](api.md#processing) `diarize`.

## Next

- [Processing](processing.md): what can be asked of a recording, and the steps
  behind it.
- [Configuration](configuration.md): Postgres, object storage, a language model
  for readings and summaries.
- [Running it](running.md): the console, upgrades, an engine on another machine.

