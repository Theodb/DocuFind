<p align="center">
  <img src="docs/images/banner.png" alt="DocuFind" width="100%">
</p>

<h3 align="center">Find anything on your Mac by describing it.</h3>
<p align="center">Documents, photos and recordings, searched by meaning, right on your Mac.</p>

<p align="center">
  <a href="https://github.com/Theodb/DocuFind/releases/latest/download/DocuFind-0.2.0.dmg"><img alt="Download for Mac" src="https://img.shields.io/badge/Download_for_Mac-0A84FF?style=for-the-badge&logo=apple&logoColor=white"></a>
</p>
<p align="center"><sub>macOS 15 or later · Running on Apple silicon · Free and open source</sub></p>
<p align="center">
  <a href="https://arxiv.org/pdf/2604.02045"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv_2604.02045-B31B1B?style=for-the-badge&labelColor=555555&logo=arxiv&logoColor=B31B1B"></a>
  <a href="https://huggingface.co/BidirLM"><img alt="BidirLM on Hugging Face" src="https://img.shields.io/badge/Hugging_Face-BidirLM--Omni-FFD21E?style=for-the-badge&labelColor=555555&logo=huggingface&logoColor=FFD21E"></a>
</p>

https://github.com/user-attachments/assets/4433cbd7-a72c-4600-b003-7dbc6344618e

# DocuFind

You remember *what* it was, not *where* you put it. Type "that sunset at the beach", "the invoice from the plumber" or "the song with the saxophone", and DocuFind finds it. Everything happens on your Mac with the open [BidirLM-Omni](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding) model: no cloud, no account, no peeking.

## What it does

- **One search for everything**: documents, PDFs (even scanned ones), photos and recordings
- **Drop it or record it**: search with a file, or with a few seconds of sound from the microphone
- **Pops up anywhere**: press **⌥ Space** in any app for a floating search bar
- **Straight to the good part**: recordings play from the matching moment, PDFs open at the right page
- **Exact words too**: invoice numbers, names, and text inside screenshots
- **Fast and fresh**: about 50 photos a minute and an hour of recordings in under a minute on an M4, and new files show up on their own

## The model behind it

DocuFind runs on [BidirLM-Omni-2.5B-Embedding](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding), our own open embedding model from BidirLM at Diabolocom Research × CentraleSupélec. It places text, images and audio in one shared space, so a few words can find a photo or a recording. It was released by [Nicolas Boizard](https://www.linkedin.com/in/nicolas-boizard/), [Théo Deschamps-Berger](https://www.linkedin.com/in/theodb), Hippolyte Gisserot-Boukhlef, Céline Hudelot and Pierre Colombo ([paper](https://arxiv.org/abs/2604.02045)).

| | Score | Among models under 3B parameters |
|---|---|---|
| Audio (MAEB) | 52.4 | #1 open data · #2 overall |
| Images (MIEB) | 56.0 | #1 open data · #4 overall |
| Text (MTEB) | 63.5 | #2 with open training data |

<sub>Rankings among models under 3B parameters from the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) (December 2026): MAEB (30 audio tasks in 159 languages), MIEB lite (51 image-text tasks in 41 languages, averaged by task type), and MTEB Multilingual v2.</sub>

## Runs natively on Apple Silicon with MLX

DocuFind runs the entire BidirLM-Omni model (text, photos and recordings) directly in-process on your Mac's Apple Silicon GPU via **Apple MLX**, with no PyTorch and no Core ML / Neural Engine compilation:

- **Zero compilation, instant setup**: weights load straight from `.safetensors` via `mmap` in ~1 second (eliminating the 8–9 minute Core ML Neural Engine build and `anecompilerd` failures). The `uv`-based installer sets up the slim runtime (~8 packages) in a few seconds.
- **Dynamic shapes & true GPU batching**: search queries run at their exact token length (not padded to 512 tokens), photos group by aspect ratio into batched GPU passes, and recordings batch across 30-second windows.
- **Instant vector search**: a persistent in-memory `float16` / MLX GPU matrix scores 100,000+ chunks in milliseconds instead of scanning SQLite BLOBs on every query.
- **Native macOS extraction**: hardware-subsampled `ImageIO` decodes HEIC/JPEG/RAW photos directly at model resolution, `PDFKit` extracts PDFs natively, and concurrent Vision OCR runs across CPU cores in parallel with GPU embedding.

### Publishing the 8-bit MLX checkpoint

DocuFind downloads the compact 8-bit MLX checkpoint ([`BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-8bit`](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-8bit), ~2.6 GB, 0.997+ cosine agreement with PyTorch) when available and automatically falls back to quantizing `BidirLM/BidirLM-Omni-2.5B-Embedding` locally on first run. To rebuild and publish it:

```sh
uv run tools/mlx/convert_mlx.py --out ./BidirLM-Omni-2.5B-Embedding-MLX-8bit --bits 8 --upload BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-8bit
```

## Get started

You need an Apple silicon Mac with macOS 15 or later.

1. [Download DocuFind](https://github.com/Theodb/DocuFind/releases/latest/download/DocuFind-0.2.0.dmg), open the disk image and drag **DocuFind** into **Applications**. Older versions and release notes are on the [Releases](https://github.com/Theodb/DocuFind/releases) page.
2. Follow the welcome guide: `uv` installs the slim runtime in seconds and downloads the MLX model once (~2.6 GB, zero compilation). Pick your folders, hit **Start Indexing**.

## Using it

Press **⌥ Space**, start typing. In results, **← →** hop between matches and **Space** plays a recording.

Prefer the terminal? It's there too:

```sh
docufind search "the invoice from the plumber"
docufind similar ~/Music/clip.m4a
docufind index ~/Documents/Notes      # refresh just this folder
```

Link it once:

```sh
sudo ln -sf /Applications/DocuFind.app/Contents/Helpers/docufind /usr/local/bin/docufind
```

## Your files stay yours

Indexing and search run entirely on your Mac. No account, no analytics, no remote servers. The internet is only used once, to install the runtime and download the model. Everything DocuFind knows lives in `~/Library/Application Support/DocuFind`; delete that folder and it's all gone.

## Build it yourself

```sh
git clone https://github.com/Theodb/DocuFind.git
cd DocuFind
./scripts/build.sh                 # builds ../DocuFind.app
./scripts/test-ui-helpers.sh       # Swift tests
python3 -m unittest discover -s backend/tests
```

You'll need the Xcode command-line tools. Curious how it works? See [backend/README.md](backend/README.md).

## License

[MIT](LICENSE). The model and the libraries it downloads have their own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
