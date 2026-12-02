# Pitch Oracle static sites

The shared React client reads the pages and data exported by each league's
existing `predictions.py` and pinned Python dependencies. The export runs in
GitHub Actions after the league's nightly artifact pipeline succeeds. React
serves page navigation, selection, filtering, chart interaction, and downloads
from the exported assets.

To build a league locally from its prepared artifacts, use the same Python
environment that runs its Streamlit app and install the frontend dependencies:

```sh
cd web-migration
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
