# Pitch Oracle static sites

The shared React client reads static page and data snapshots. The exporter
compiles each league's existing page declarations against the snapshot interface.
It uses the league's pinned data dependencies and runs without Streamlit. GitHub
Actions exports the snapshots after the nightly artifact pipeline succeeds.
React handles navigation, selection, filtering, charts, and downloads.

To build a league locally from its prepared artifacts, install its data
dependencies and the frontend dependencies:

```sh
cd web-migration
python snapshot_requirements.py /path/to/league/requirements.txt > static-requirements.txt
python -m pip install -r static-requirements.txt 'scikit-learn>=1.7,<2' 'xgboost>=2' 'plotly>=5' 'pyarrow>=18' 'altair>=5,<6' 'matplotlib>=3.8'
python export_site.py --consumer /path/to/league --output public
cp headers public/_headers
npm ci
npm run build
npm run preview
```

The `--route` option accepts one or more Streamlit path slugs for a local
partial build. Use a fresh generated output directory for a new artifact set.

The league's **Build static React site** workflow builds a downloadable
`pitch-oracle-static-site` artifact from the branch. Nightly hosting runs after
successful data and prediction jobs on the default branch. Set the repository
variable `CLOUDFLARE_WORKER_NAME` and configure repository secrets
`CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` to enable publication. The token
needs Workers Scripts write access in the designated account.

The uploaded `dist/` includes static assets and client routes for Cloudflare
Workers Static Assets. The React site uses the league's selected Cloudflare
Worker name, and deploys the completed data and frontend as one version.
