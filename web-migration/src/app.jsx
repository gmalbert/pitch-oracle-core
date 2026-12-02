import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/source-sans-3";
import { Blocks } from "./blocks.jsx";
import { readJson } from "./data.js";
import "./style.css";

function currentRoute(site) {
  const path = decodeURIComponent(window.location.pathname).replace(/^\/|\/$/g, "");
  return site.pages.find((page) => page.path === path)
    ?? site.pages.find((page) => page.default)
    ?? site.pages[0];
}

function routeUrl(route) {
  return route.default ? "/" : `/${route.path}`;
}

function Icon({ icon }) {
  if (!icon) return null;
  const material = icon.match(/^:material:(.+):$/);
  return <span aria-hidden="true" className={material ? "material-symbols-rounded" : undefined}>
    {material ? material[1] : icon}
  </span>;
}

async function selectPage(url, choices, query) {
  let branch = await readJson(url);
  while (!branch.page) {
    const linked = branch.links?.[query.get(branch.queryKey)];
    const selection = choices[branch.control] ?? linked ?? branch.selected;
    branch = await readJson(branch.options[selection] ?? branch.options[branch.selected]);
  }
  return branch.page;
}

function Site({ site }) {
  const [route, setRoute] = useState(() => currentRoute(site));
  const [choices, setChoices] = useState({});
  const [query, setQuery] = useState(() => new URLSearchParams(location.search));
  const [filters, setFilters] = useState({});
  const [night, setNight] = useState(() => {
    const saved = sessionStorage.getItem("pitch-oracle-theme");
    const hour = new Date().getHours();
    return saved ? saved === "night" : hour < site.dayStart || hour >= site.dayEnd;
  });
  const [page, setPage] = useState(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(() => window.innerWidth > 760);

  useEffect(() => {
    function restoreRoute() {
      setRoute(currentRoute(site));
      setQuery(new URLSearchParams(location.search));
      setChoices((previous) => Object.fromEntries(Object.entries(previous).filter(([key]) => key.startsWith("sidebar:"))));
      setFilters({});
      window.scrollTo(0, 0);
    }
    window.addEventListener("popstate", restoreRoute);
    function followLink(event) {
      if (event.button || event.altKey || event.ctrlKey || event.shiftKey || event.metaKey) return;
      const link = event.target.closest("a[href]");
      if (!link || link.target || link.hasAttribute("download")) return;
      const url = new URL(link.href);
      if (url.origin !== location.origin || url.hash || !site.pages.some(
        (candidate) => routeUrl(candidate) === url.pathname || `/${candidate.path}` === url.pathname
      )) return;
      event.preventDefault();
      history.pushState({}, "", url);
      restoreRoute();
    }
    document.addEventListener("click", followLink);
    return () => {
      document.removeEventListener("click", followLink);
      window.removeEventListener("popstate", restoreRoute);
    };
  }, [site]);

  useEffect(() => {
    let live = true;
    setError("");
    selectPage(night ? route.night : route.day, choices, query)
      .then((value) => {
        if (!live) return;
        setPage({ route: route.path, value });
        const params = new URLSearchParams(location.search);
        for (const [key, item] of Object.entries(value.query)) params.set(key, item);
        history.replaceState(history.state, "", location.pathname + (params.size ? `?${params}` : ""));
      })
      .catch((reason) => { if (live) setError(reason.message); });
    return () => { live = false; };
  }, [route, choices, query, night]);

  useEffect(() => { document.title = site.title; }, [site.title]);

  const visible = page?.route === route.path ? page.value : null;
  const blockProps = {
    query,
    choices,
    filters: { ...(query.has("fixture") ? { "Search fixture, model, revision, result, or score": query.get("fixture") } : {}), ...filters },
    setFilter: (key, value) => setFilters((previous) => ({ ...previous, [key]: value })),
    choose: (control, value) => setChoices((previous) => {
      const next = { ...previous };
      for (const key of control.exclusive ?? []) delete next[key];
      next[control.id] = value;
      return next;
    }),
    toggleTheme: () => {
      sessionStorage.setItem("pitch-oracle-theme", night ? "day" : "night");
      setNight(!night);
    },
  };
  const groups = new Map();
  for (const item of site.pages) {
    if (!groups.has(item.group)) groups.set(item.group, []);
    groups.get(item.group).push(item);
  }

  return <div className="app" data-testid="stAppViewContainer" data-theme={night ? "night" : "day"}>
    <header className="toolbar" data-testid="stHeader">
      <button aria-label={open ? "Close sidebar" : "Open sidebar"} aria-expanded={open} onClick={() => setOpen(!open)}>
        <Icon icon={open ? ":material/left_panel_close:" : ":material/left_panel_open:"} />
      </button>
    </header>
    {open && <aside className="sidebar" data-testid="stSidebar">
      <div data-testid="stSidebarContent">
        <nav aria-label="Pages" data-testid="stSidebarNav">
          {[...groups].map(([group, pages]) => <div key={group} className="navigation-group">
            {group && <div className="navigation-label">{group}</div>}
            {pages.map((item) => <a key={item.path} href={routeUrl(item)} data-testid="stSidebarNavLink"
              aria-current={route.path === item.path ? "page" : undefined}>
              <Icon icon={item.icon} /><span>{item.title}</span>
            </a>)}
          </div>)}
        </nav>
        {visible && <Blocks items={visible.sidebar} {...blockProps} />}
      </div>
    </aside>}
    <main data-testid="stMain">
      <div data-testid="stMainBlockContainer">
        {error ? <p role="alert">{error}</p> :
          visible ? <Blocks items={visible.main} {...blockProps} /> : <p role="status">Loading…</p>}
      </div>
    </main>
  </div>;
}

const root = createRoot(document.getElementById("root"));
readJson("/site.json")
  .then((site) => root.render(<Site site={site} />))
  .catch((reason) => root.render(<main><p role="alert">{reason.message}</p></main>));
