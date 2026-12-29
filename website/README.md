# KGE-LANG documentation site

Bilingual (English / 简体中文) documentation site built with [docmd](https://docmd.io) from Markdown.

## Local preview

Node.js 20+ is required (Node.js 22 recommended):

```bash
cd website
npm install
npm run dev       # development preview
npm run validate  # validate internal links and containers
npm run build     # static output in website/site/
```

## Structure

```text
website/
├── docmd.config.json       # site title, URL/base, i18n, navigation, plugins
├── package.json            # docmd dependency and scripts
├── assets/images/          # KGE-LANG logo/favicon
└── docs/
    ├── en/                 # default locale pages + navigation in config
    └── zh/                 # Chinese pages + navigation.json
```

The default locale renders at `/`; Chinese renders at `/zh/`. The configured URL is
`https://xuefenghao5121.github.io/kge-lang` so docmd automatically applies the
`/kge-lang/` base path for GitHub Pages.

## Current docs

The site has been consolidated to remove experimental logs; scenario pages keep current results, boundaries and reproduction links. OpenFold includes a code walkthrough and KGE-bound auto-planning/same-strategy manual baseline/dynamic e2e results; roadmap tracks ongoing and remaining tasks.

## Features

The docmd build outputs the static site plus offline search, `llms.txt` /
`llms-full.txt`, an OKF knowledge bundle, sitemap/robots, and a local MCP-ready
documentation cache.

## Deployment

`.github/workflows/docs.yml` builds and deploys `website/site` to GitHub Pages on
push. In repository settings, set **Pages → Build and deployment → Source** to
**GitHub Actions**.
