"""Build React page data from the consumer's existing Streamlit render functions."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from contextvars import ContextVar
from datetime import date, datetime, timezone
from functools import cache
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import streamlit as st


RISK_BUTTONS = {"📊 All", "🟢 Low", "🟡 Moderate", "🔴 High", "🚨 Critical"}


class EndPage(Exception):
    """Stop rendering after a consumer displays its normal empty state."""


class Countdown:
    def __init__(self, fixtures):
        self.fixtures = fixtures


def scalar(value):
    return value.isoformat() if isinstance(value, date) else str(value)


class Snapshot:
    def __init__(self, root: Path, output: Path):
        self.root = root
        self.output = output
        self.target = ContextVar("target")
        self.paths = set()
        self.catalog = []

    def asset(self, value: bytes, extension: str, folder: str = "assets") -> str:
        path = f"{folder}/{sha256(value).hexdigest()[:24]}{extension}"
        if path not in self.paths:
            if len(value) > 25 * 1024**2:
                raise ValueError(f"Cloudflare's 25 MiB asset limit exceeded by {path}")
            destination = self.output / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(value)
            self.paths.add(path)
        return f"/{path}"

    def data(self, value, folder="content"):
        return self.asset(json.dumps(
            value, default=scalar, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode(), ".json", folder)

    def page(self, target, *, title, icon="", url_path=None, default=False, **_):
        path = url_path or Path(target).stem
        return SimpleNamespace(target=target, title=title, icon=icon, path=path, url_path="" if default else path)

    def navigation(self, groups, **_):
        if not isinstance(groups, dict):
            groups = {"": groups}
        self.catalog = [
            {"group": group, "title": page.title, "path": page.path, "icon": page.icon, "default": not page.url_path}
            for group, pages in groups.items() for page in pages
        ]
        for pages in groups.values():
            for page in pages:
                if page.path == self.route or (self.route is None and not page.url_path):
                    def render(target=page.target):
                        if callable(target):
                            target()
                        else:
                            namespace = runpy.run_path(str(self.root / target), run_name="__main__")
                            if self.head_to_head:
                                self.bind_head_to_head(namespace["hist_df"])
                    return SimpleNamespace(run=render, url_path=page.url_path)
        return SimpleNamespace(run=lambda: None, url_path="")

    def render(self, route, choices=(), *, night=False, query=None):
        self.route = route
        self.choices = choices
        self.controls = []
        self.filters = []
        self.filtered_download = None
        self.head_to_head = {}
        self.params = dict(query or {})
        if (self.root / "themes.py").is_file():
            self.params.update(hour="0" if night else "12", browser_hour="0" if night else "12")
        self.main = []
        self.sidebar = Element(self, [], sidebar=True)
        self.settings = {}
        base = Element(self, self.main)
        self.target.set(self.main)
        methods = (
            "altair_chart", "button", "caption", "columns", "container", "dataframe", "date_input",
            "divider", "download_button", "error", "expander", "header", "image", "info", "json",
            "line_chart", "markdown", "metric", "multiselect", "plotly_chart", "radio", "segmented_control",
            "selectbox", "slider", "subheader", "success", "table", "tabs", "text_input", "title",
            "warning", "write", "code", "html", "iframe",
        )
        # Midnight and noon in fixed-offset zones give the existing theme code
        # its two states, independently of the build machine's local time.
        hour = datetime.now(timezone.utc).hour
        offset = ((int(not night) * 12 - hour + 12) % 24) - 12
        zone = f"Etc/GMT{(-offset):+}" if offset else "UTC"
        with ExitStack() as stack:
            for name in methods:
                stack.enter_context(patch.object(st, name, getattr(base, name)))
            for name, value in {
                "Page": self.page, "navigation": self.navigation, "sidebar": self.sidebar,
                "set_page_config": self.settings.update, "stop": self.stop, "rerun": self.stop,
                "session_state": {}, "context": SimpleNamespace(timezone=zone, timezone_offset=None),
                "query_params": self.params,
            }.items():
                stack.enter_context(patch.object(st, name, value))
            try:
                runpy.run_path(str(self.root / "predictions.py"), run_name="__main__")
            except EndPage:
                pass
        if self.filtered_download:
            self.bind_filtered_content(self.main, self.filtered_download)
        return {"main": self.main, "sidebar": self.sidebar.items,
                "query": {key: value for key, value in self.params.items() if key not in {"hour", "browser_hour"}}}

    @classmethod
    def bind_filtered_content(cls, items, source):
        for block in items:
            if block["kind"] == "raw-summary" or (
                block["kind"] == "expander" and "Match Commentary" in block["label"]
            ):
                block["data"] = source
            cls.bind_filtered_content(block.get("items", []), source)

    def bind_head_to_head(self, matches):
        columns = {
            "MatchDate": "Date", "HomeTeam": "HomeTeam", "FullTimeHomeGoals": "HG",
            "FullTimeAwayGoals": "AG", "AwayTeam": "AwayTeam", "FullTimeResult": "FTR",
        }
        frame = matches.reindex(columns=columns).sort_values("MatchDate", ascending=False).rename(columns=columns)
        table = {"columns": list(frame.columns), "rows": json.loads(frame.to_json(orient="values", date_format="iso"))}
        self.head_to_head["data"] = self.data(table, "tables")

    @staticmethod
    def stop():
        raise EndPage()

    def variants(self, route, choices=(), *, night=False, page=None, index=0):
        if page is None:
            page = self.render(route, choices, night=night)
        controls = list(self.controls)
        if index == len(controls):
            return self.data({"page": page})
        control = controls[index]
        selected = control["selected"]
        if not control["replay"]:
            return self.variants(route, choices, night=night, page=page, index=index + 1)
        paths = {}
        results = {}
        for position in [selected, *(i for i in range(len(control["options"])) if i != selected)]:
            self.controls = controls
            previous = choices + (None,) * max(0, index - len(choices))
            branch = previous + (position,)
            view = page if position == selected else self.render(route, branch, night=night)
            results[position] = view["query"]
            paths[position] = self.variants(
                route, branch, night=night, page=view, index=index + 1
            )
        query_keys = set.intersection(*(set(result) for result in results.values()))
        query_key = next((key for key in sorted(query_keys)
                          if len({result[key] for result in results.values()}) == len(results)), None)
        node = {"control": control["id"], "selected": selected, "options": paths}
        if query_key:
            node.update(queryKey=query_key, links={result[query_key]: pos for pos, result in results.items()})
        return self.data(node)

    def export(self, routes: list[str]):
        # The graph is immutable for the build. Validate and read input files
        # once across reruns, while returning copies to page renderers.
        static = Path(st.__file__).parent / "static" / "static" / "media"
        font = next(static.glob("MaterialSymbols-Rounded.*.woff2"), None)
        if font:
            target = self.output / "fonts" / "material-symbols-rounded.woff2"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(font.read_bytes())
        with ExitStack() as stack:
            self.cache_sources(stack)
            if (self.root / "themes.py").is_file() and (self.root / "utils.py").is_file():
                import utils
                if hasattr(utils, "next_match_countdown"):
                    stack.enter_context(patch.object(utils, "next_match_countdown", Countdown))
            self.export_pages(routes)

    @staticmethod
    def cache_sources(stack):
        if find_spec("pitch_oracle_core") is None:
            return
        import pitch_oracle_core.app_factory as app_factory
        import pitch_oracle_core.ui_pages as ui_pages
        from pitch_oracle_core.artifacts.repository import ArtifactRepository

        from_manifest = cache(ArtifactRepository.from_manifest.__func__)
        stack.enter_context(patch.object(ArtifactRepository, "from_manifest", classmethod(from_manifest)))
        stack.enter_context(patch.object(app_factory, "validate_cache", cache(app_factory.validate_cache)))
        cached_csv = cache(ui_pages._read_csv)
        stack.enter_context(patch.object(ui_pages, "_read_csv", lambda filename: cached_csv(filename).copy()))

    def export_pages(self, routes):
        self.render(None)
        catalog, settings = self.catalog[:], dict(self.settings)
        if not catalog:
            raise RuntimeError("The Streamlit entrypoint did not register any pages. Check the consumer cache.")
        for item in catalog:
            if routes and item["path"] not in routes:
                continue
            item["day"] = self.variants(item["path"])
            item["night"] = self.variants(item["path"], night=True)
            print(f"Exported {item['title']}", flush=True)
        legacy_custom = (self.root / "themes.py").is_file()
        index = {
            "version": 1, "title": settings.get("page_title", "Pitch Oracle"),
            "dayStart": 6 if legacy_custom else 7, "dayEnd": 20 if legacy_custom else 19,
            "pages": [item for item in catalog if "day" in item],
        }
        if not index["pages"]:
            raise ValueError("No requested routes were found")
        (self.output / "site.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")


class Element:
    _id = "static-export"

    def __init__(self, app: Snapshot, items=None, *, sidebar=False):
        self.app = app
        self.items = items
        self.sidebar = sidebar
        self.tokens = []

    def __enter__(self):
        self.tokens.append(self.app.target.set(self.items))
        return self

    def __exit__(self, *_):
        self.app.target.reset(self.tokens.pop())

    def emit(self, kind, **properties):
        (self.items if self.items is not None else self.app.target.get()).append({"kind": kind, **properties})

    def group(self, kind, **properties):
        items = []
        self.emit(kind, items=items, **properties)
        return Element(self.app, items, sidebar=self.sidebar)

    def title(self, text, **_):
        self.emit("title", text=str(text))

    def header(self, text, **_):
        self.emit("header", text=str(text))

    subheader = header

    def caption(self, text, **_):
        self.emit("caption", text=str(text))

    def markdown(self, body, unsafe_allow_html=False, **_):
        body = str(body).strip()
        if body.startswith("<style>") and body.endswith("</style>"):
            self.emit("style", text=body[7:-8])
        else:
            bindings = []
            if 'class="lt-tbl"' in body:
                marker = r"\bT_[0-9a-f]{5}\b"
                if re.search(marker, body):
                    digest = sha256(re.sub(marker, "Table", body).encode()).hexdigest()[:12]
                    body = re.sub(marker, f"T_{digest}", body)
                bindings = self.table_filters(["Date", "HomeTeam", "AwayTeam", "Season", "FTR"])
            self.emit("markdown", text=body, html=unsafe_allow_html, bindings=bindings)

    def html(self, body, **_):
        self.markdown(body, unsafe_allow_html=True)

    def iframe(self, body, **_):
        if "window.parent.location" in body and "getHours()" in body:
            return
        raise ValueError("The static exporter encountered an unsupported iframe")

    def code(self, body, language="text", **_):
        self.emit("code", text=str(body), language=language)

    def write(self, *values, **_):
        for value in values:
            if isinstance(value, (pd.DataFrame, pd.Series)):
                self.dataframe(value)
            elif self.app.route == "raw_data" and str(value).startswith("**") and " matches**" in str(value):
                self.emit("raw-summary", text=str(value))
            else:
                self.markdown(str(value))

    def message(self, level, text):
        self.emit("message", level=level, text=str(text))

    def info(self, text, **_):
        if isinstance(text, Countdown):
            fixtures = text.fixtures
            if fixtures is not None and not fixtures.empty:
                dates = pd.to_datetime(fixtures["Date"], errors="coerce", utc=True)
                times = fixtures.get("Time", pd.Series(index=fixtures.index, dtype=str)).fillna("")
                kickoff = pd.to_datetime(dates.dt.strftime("%Y-%m-%d").fillna("") + " " + times.astype(str),
                                         errors="coerce", utc=True, format="mixed").fillna(dates)
                records = pd.DataFrame({"kickoff": kickoff, "home": fixtures["HomeTeam"], "away": fixtures["AwayTeam"]})
                self.emit("countdown", url=self.app.data(json.loads(records.dropna().to_json(
                    orient="records", date_format="iso"
                ))))
        else:
            self.message("info", text)

    def warning(self, text, **_):
        self.message("warning", text)

    def error(self, text, **_):
        self.message("error", text)

    def success(self, text, **_):
        self.message("success", text)

    def metric(self, label, value, delta=None, **_):
        self.emit("metric", label=label, value=value, delta=delta)

    def divider(self):
        self.emit("divider")

    def expander(self, label, expanded=False, *, icon=None, **_):
        return self.group("expander", label=label, expanded=expanded, icon=icon)

    def container(self, *, border=False, **_):
        return self.group("container", border=border)

    def columns(self, spec, *, vertical_alignment="top", **_):
        sizes = [1] * spec if isinstance(spec, int) else list(spec)
        content = self.group("columns", sizes=sizes, alignment=vertical_alignment)
        return [content.group("column") for _ in sizes]

    def tabs(self, tabs, **_):
        content = self.group("tabs")
        return [content.group("tab", label=label) for label in tabs]

    def choice(self, style, label, options, *, index=0, format_func=str, key=None, disabled=False, help=None, replay=True):
        options = list(options)
        control_index = len(self.app.controls)
        selected = self.app.choices[control_index] if control_index < len(self.app.choices) else None
        selected = index if selected is None else selected
        selected = selected if options and selected is not None and selected < len(options) else None
        control = {
            "id": f"sidebar:{key or label}" if self.sidebar else key or label,
            "style": style, "label": label, "options": [str(format_func(option)) for option in options],
            "selected": selected, "disabled": disabled or not options, "help": help,
            "replay": replay and not disabled and len(options) > 1 and selected is not None,
        }
        self.app.controls.append(control)
        self.emit("choice", control=control)
        return options[selected] if selected is not None else None

    def selectbox(self, label, options, index=0, format_func=str, *, key=None, disabled=False, help=None, **_):
        if key in {"h2h_t1", "h2h_t2"}:
            values = list(options)
            if key == "h2h_t1":
                self.app.head_to_head["teams"] = values
            return values[index]
        mode = {"Season": "raw-season", "Team": "raw-team", "Result": "raw-result"}.get(label)
        if self.app.route == "raw_data" and not self.sidebar and mode:
            values = list(options)
            self.emit("filter", type="select", id=mode, label=label, options=[str(format_func(item)) for item in values],
                      value=str(values[index]))
            self.app.filters.append({"id": mode, "mode": mode, "default": str(values[index])})
            return values[index]
        return self.choice("select", label, options, index=index, format_func=format_func, key=key, disabled=disabled, help=help)

    def radio(self, label, options, index=0, format_func=str, *, horizontal=False, **kwargs):
        return self.choice("inline" if horizontal else "radio", label, options, index=index, format_func=format_func,
                           **{name: kwargs[name] for name in ("key", "disabled", "help") if name in kwargs})

    def segmented_control(self, label, options, *, default=None, format_func=str, key=None, disabled=False, help=None, **_):
        options = list(options)
        return self.choice("segments", label, options, index=options.index(default) if default in options else 0,
                           format_func=format_func, key=key, disabled=disabled, help=help)

    def button(self, label, *, key=None, disabled=False, **_):
        if "Switch to" in label:
            self.emit("theme", label=label)
            return False
        if label == "Fetch latest Odds-API.io prices":
            self.emit("refresh", label="Reload published odds and predictions")
            return False
        if label == "🔍 Analyse H2H" and self.app.head_to_head:
            self.emit("head-to-head", configuration=self.app.head_to_head, label=label)
            return False
        prior_risk = any(
            control["label"] in RISK_BUTTONS and control["selected"] == 1 for control in self.app.controls
        )
        selected = self.choice("button", label, [False, True], key=key, disabled=disabled)
        if label in RISK_BUTTONS:
            self.app.controls[-1].update(exclusive=list(sorted(RISK_BUTTONS)))
            if prior_risk:
                self.app.controls[-1]["replay"] = False
                return False
        return selected

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, *, key=None, disabled=False, help=None, **_):
        if disabled or isinstance(value, (tuple, list)):
            self.emit("range", label=label, min=min_value, max=max_value, value=value, step=step, disabled=True)
            return value
        step = step or 1
        options = [round(min_value + index * step, 8) for index in range(round((max_value - min_value) / step) + 1)]
        return self.choice("slider", label, options, index=options.index(value) if value in options else 0,
                           key=key, help=help)

    def date_input(self, label, value="today", min_value=None, max_value=None, *, key=None, **_):
        self.emit("filter", type="date", label=label, id=key or label, value=value, min=min_value, max=max_value)
        if key in {"date_from", "date_to"}:
            self.app.filters.append({"id": key, "mode": key.removeprefix("date_"), "default": value})
        return value

    def multiselect(self, label, options, default=None, format_func=str, *, key=None, **_):
        options = list(options)
        default = list(default or [])
        self.emit("filter", type="multi", label=label, id=key or label, options=[str(format_func(item)) for item in options],
                  values=[str(item) for item in options], value=[str(item) for item in default])
        mode = {"team_filter": "team", "Model": "model"}.get(key or label)
        if mode:
            self.app.filters.append({"id": key or label, "mode": mode, "default": [str(item) for item in default]})
        return default

    def text_input(self, label, value="", *, key=None, **_):
        if label.startswith("Search fixture,"):
            columns = ["fixture_id", "model_id", "revision_label", "result_status",
                       "actual_outcome", "actual_home_goals", "actual_away_goals"]
            self.app.filters.append({"id": key or label, "mode": "search", "columns": columns, "default": ""})
            self.emit("filter", type="text", label=label, id=key or label, value=value, query="fixture")
        else:
            self.emit("filter", type="text", label=label, id=key or label, value=value)
        return value

    def dataframe(self, data=None, *, hide_index=None, height=None, column_config=None, **_):
        styles = {}
        display = {}
        if hasattr(data, "_translate"):
            translated = data._compute()._translate(False, False)
            for rule in translated["cellstyle"]:
                for cell in rule["selectors"]:
                    styles[cell] = dict(rule["props"])
            for row in translated["body"]:
                for cell in row:
                    if cell["type"] == "td" and str(cell["value"]) != cell["display_value"]:
                        display[cell["id"]] = cell["display_value"]
            data = data.data
        frame = pd.DataFrame(data)
        show_index = hide_index is False or (hide_index is None and not isinstance(frame.index, pd.RangeIndex))
        padding = frame.index.nlevels if show_index else 0
        if show_index:
            frame = frame.reset_index(allow_duplicates=True)
        elif column_config:
            hidden = [name for name, config in column_config.items() if config is None and name in frame]
            frame = frame.drop(columns=hidden)
        columns = [str(name) for name in frame.columns]
        rows = json.loads(frame.to_json(orient="values", date_format="iso", default_handler=str))
        table = self.app.data({
            "columns": columns, "rows": rows, "styles": styles, "display": display, "padding": padding,
            "config": {str(key): value for key, value in (column_config or {}).items()},
        }, "tables")
        bindings = self.table_filters(columns)
        self.emit("table", url=table, height=height, bindings=bindings)

    table = dataframe

    def table_filters(self, columns):
        required = {"model": {"model_id"}, "search": {"fixture_id"}, "team": {"HomeTeam", "AwayTeam"},
                    "from": {"Date"}, "to": {"Date"}, "raw-season": {"Season"},
                    "raw-team": {"HomeTeam", "AwayTeam"}}
        return [item for item in self.app.filters
                if ({"FTR", "FullTimeResult"}.intersection(columns) if item["mode"] == "raw-result"
                    else required[item["mode"]].issubset(columns))]

    def json(self, body, **_):
        self.emit("code", text=json.dumps(body, default=scalar, ensure_ascii=False, indent=2))

    def plotly_chart(self, figure, **_):
        import plotly.io as pio
        self.emit("chart", engine="plotly", url=self.app.asset(pio.to_json(figure).encode(), ".json", "charts"))

    def altair_chart(self, chart, **_):
        self.emit("chart", engine="vega-lite", url=self.app.asset(chart.to_json().encode(), ".json", "charts"))

    def line_chart(self, data, *, x=None, y=None, **_):
        import altair as alt
        frame = pd.DataFrame(data)
        if x is None:
            frame = frame.reset_index()
            x = frame.columns[0]
        values = [y] if isinstance(y, str) else list(y or frame.columns.drop(x))
        if not frame.empty and values:
            chart_data = frame.melt(id_vars=[x], value_vars=values, var_name="Series", value_name="Value")
            chart = alt.Chart(chart_data).mark_line().encode(x=x, y="Value:Q", color="Series:N", tooltip=[x, "Series", "Value"])
            self.altair_chart(chart.interactive())

    def image(self, image, *, width=None, caption=None, **_):
        path = Path(image)
        url = self.app.asset(path.read_bytes(), path.suffix)
        self.emit("image", url=url, width=width, caption=caption, alt=path.stem.replace("_", " "))

    def download_button(self, label, data, file_name="download", mime="application/octet-stream", **_):
        if isinstance(data, str):
            data = data.encode()
        elif hasattr(data, "getvalue"):
            data = data.getvalue()
        if self.app.filters and (mime == "text/csv" or file_name == "forecast-ledger.csv"):
            import csv
            rows = list(csv.reader(data.decode("utf-8").splitlines(keepends=True)))
            columns = rows.pop(0) if rows else []
            bindings = self.table_filters(columns)
            if bindings:
                table = self.app.data({"columns": columns, "rows": rows}, "tables")
                self.app.filtered_download = {"table": table, "bindings": bindings}
                self.emit("download", label=label, name=file_name, bindings=bindings,
                          table=table)
                return False
        url = self.app.asset(data, Path(file_name).suffix, "downloads")
        self.emit("download", label=label, url=url, name=file_name, mime=mime)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consumer", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", action="append", default=[])
    args = parser.parse_args()
    root, output = args.consumer.resolve(), args.output.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    output.mkdir(parents=True, exist_ok=True)
    Snapshot(root, output).export(args.route)


if __name__ == "__main__":
    main()
