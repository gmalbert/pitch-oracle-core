import { useEffect, useId, useRef, useState } from "react";
import DOMPurify from "dompurify";
import { marked } from "marked";
import { readJson } from "./data.js";

function Markdown({ text, html, caption = false, bindings = [], filters }) {
  const escape = (source) => source.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  let rendered = html && /^</.test(text) ? text : marked.parse(html ? text : escape(text));
  if (bindings.length) {
    const document = new DOMParser().parseFromString(rendered, "text/html");
    const table = document.querySelector("table");
    if (table) {
      const nodes = Array.from(table.querySelectorAll("tbody tr"));
      const columns = Array.from(table.querySelectorAll("thead th"), (cell) => cell.textContent.trim());
      const rows = nodes.map((row) => Array.from(row.querySelectorAll("td"), (cell) => cell.textContent.trim()));
      const kept = new Set(filteredRows({ columns, rows }, bindings, filters).map(({ position }) => position));
      nodes.forEach((node, index) => { if (!kept.has(index)) node.remove(); });
      rendered = document.head.innerHTML + document.body.innerHTML;
    }
  }
  return <div data-testid={caption ? "stCaptionContainer" : "stMarkdownContainer"}
    dangerouslySetInnerHTML={{ __html: DOMPurify.sanitize(rendered, { ADD_TAGS: ["style"], FORCE_BODY: true }) }} />;
}

function Choice({ control, choices, choose }) {
  const id = useId();
  const { label, options, style, disabled, help } = control;
  const requested = choices[control.id];
  const selected = requested != null && options[requested] != null ? requested : control.selected;
  const select = (index) => choose(control, index);
  if (style === "button") return <button type="button" title={help} disabled={disabled} onClick={() => select(1)}>{label}</button>;
  if (style === "slider" || style === "select") return <label className="field" htmlFor={id} title={help}>
    {label}
    {style === "slider" ? <><output>{options[selected]}</output>
      <input id={id} aria-label={label} type="range" min="0" max={options.length - 1} value={selected ?? 0} disabled={disabled}
        onChange={(event) => select(Number(event.target.value))} /></> :
      <select id={id} aria-label={label} value={selected ?? ""} disabled={disabled} onChange={(event) => select(Number(event.target.value))}>
        {selected == null && <option value="">Choose an option</option>}
        {options.map((option, index) => <option key={index} value={index}>{option}</option>)}
      </select>}
  </label>;
  return <fieldset className={`choice ${style}`} title={help}><legend>{label}</legend>
    {options.map((option, index) => <label key={index}>
      <input type="radio" name={id} checked={index === selected} disabled={disabled} onChange={() => select(index)} />
      {option}
    </label>)}
  </fieldset>;
}

function Filter({ block, value, setFilter }) {
  const id = useId();
  const update = (event) => setFilter(block.id, event.target.value);
  if (block.type === "multi") return <MultiSelect block={block} value={value} onChange={(items) => setFilter(block.id, items)} />;
  if (block.type === "select") return <label className="field" htmlFor={id}>{block.label}
    <select id={id} value={value} onChange={update}>{block.options.map((option) => <option key={option}>{option}</option>)}</select>
  </label>;
  return <label className="field" htmlFor={id}>{block.label}
    <input id={id} type={block.type} value={value} min={block.min} max={block.max} onChange={update} />
  </label>;
}

function MultiSelect({ block, value, onChange }) {
  const [search, setSearch] = useState("");
  const [open, setOpen] = useState(false);
  const id = useId();
  const active = block.values.filter((item) => value.includes(item));
  return <div className="multi field" onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }}>
    <label htmlFor={id}>{block.label}</label>
    <div className="multi-input">
      {active.map((item) => <button type="button" key={item} aria-label={`Remove ${item}`}
        onClick={() => onChange(value.filter((entry) => entry !== item))}>
        {block.options[block.values.indexOf(item)]} ×
      </button>)}
      <input id={id} value={search} onFocus={() => setOpen(true)}
        placeholder={active.length === 0 ? "Choose options" : undefined}
        onChange={(event) => setSearch(event.target.value)} />
      <button type="button" aria-label="Show options" aria-expanded={open} onClick={() => setOpen(!open)}>⌄</button>
    </div>
    {open && <ul className="multi-options">
      {block.options.map((option, index) => option.toLowerCase().includes(search.toLowerCase()) &&
        !active.includes(block.values[index]) && <li key={index}>
          <button type="button" onClick={() => {
            onChange([...value, block.values[index]]);
            setSearch("");
            setOpen(false);
          }}>{option}</button>
        </li>)}
    </ul>}
  </div>;
}

function cellText(value, options) {
  if (value === null) return "";
  const config = options?.type_config;
  const format = config?.format;
  if (typeof value === "number") {
    if (format === "percent") return new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 }).format(value);
    const match = typeof format === "string" && format.match(/^%(\+)?(?:\.(\d+))?([df%])(%+)?$/);
    if (match) {
      const [, sign, digits, unit, suffix] = match;
      return (sign && value >= 0 ? "+" : "") + (value * (unit === "%" ? 100 : 1)).toFixed(Number(digits ?? (unit === "d" ? 0 : 2))) + (unit === "%" || suffix ? "%" : "");
    }
  }
  if (typeof value === "object") return JSON.stringify(value);
  if (config?.type === "date" && format === "MMM D, YYYY" && /^\d{4}-\d\d-\d\d/.test(value)) {
    return new Intl.DateTimeFormat("en", { dateStyle: "medium", timeZone: "UTC" }).format(new Date(value));
  }
  return String(value);
}

export function filteredRows(table, bindings, filters) {
  const index = (column) => table.columns.indexOf(column);
  const value = (row, column) => row[index(column)];
  return table.rows.map((row, position) => ({ row, position })).filter(({ row }) =>
    (bindings ?? []).every((binding) => {
      const active = filters[binding.id] ?? binding.default;
      if (binding.mode.startsWith("raw-") && active === binding.default) return true;
      if (binding.mode === "raw-season") return String(value(row, "Season")) === active;
      if (binding.mode === "raw-team") return ["HomeTeam", "AwayTeam"].some((column) => String(value(row, column)) === active);
      if (binding.mode === "raw-result") return String(value(row, "FTR") ?? value(row, "FullTimeResult")) === active[0];
      if (binding.mode === "model") return !table.columns.includes("model_id") || active.includes(String(value(row, "model_id")));
      if (binding.mode === "team") return !active.length || ["HomeTeam", "AwayTeam"].some((column) => active.includes(String(value(row, column))));
      if (binding.mode === "from") return !active || String(value(row, "Date")).slice(0, 10) >= active;
      if (binding.mode === "to") return !active || String(value(row, "Date")).slice(0, 10) <= active;
      if (!active) return true;
      let search;
      try { search = new RegExp(active, "i"); } catch { return false; }
      return binding.columns.some((column) => search.test(String(value(row, column) ?? "")));
    }));
}

function useJson(url) {
  const [loaded, setLoaded] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    readJson(url)
      .then((data) => { if (active) { setLoaded({ url, data }); setError(""); } })
      .catch((reason) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, [url]);
  return [loaded?.url === url ? loaded.data : null, error];
}

function Countdown({ block }) {
  const [fixtures] = useJson(block.url);
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 15_000);
    return () => clearInterval(timer);
  }, []);
  const upcoming = fixtures?.map((fixture) => ({ ...fixture, remaining: Date.parse(fixture.kickoff) - now }))
    .filter(({ remaining }) => remaining > 0).sort((first, second) => first.remaining - second.remaining)[0];
  if (!upcoming) return null;
  const minutes = Math.floor(upcoming.remaining / 60_000);
  return <div className="message info">⏱️ Next: <strong>{upcoming.home} vs {upcoming.away}</strong><br />
    {Math.floor(minutes / 1440)}d {Math.floor(minutes / 60) % 24}h {minutes % 60}m
  </div>;
}

function styleObject(properties) {
  return Object.fromEntries(Object.entries(properties).map(([key, value]) =>
    [key.replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), value]));
}

function saveTable(columns, rows, filename) {
  const csvField = (value) => {
    const text = String(value ?? "");
    return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
  };
  const csv = [columns, ...rows].map((row) => row.map(csvField).join(",")).join("\n") + "\n";
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Table({ block, filters }) {
  const [data, error] = useJson(block.url);
  const [sort, setSort] = useState(null);
  const [search, setSearch] = useState("");
  const [searching, setSearching] = useState(false);
  const frame = useRef(null);
  if (error) return <p role="alert">{error}</p>;
  if (!data) return <p role="status">Loading table…</p>;
  const rows = filteredRows(data, block.bindings, filters).filter(({ row }) => !search ||
    row.some((cell) => String(cell ?? "").toLowerCase().includes(search.toLowerCase())));
  if (sort) rows.sort((a, b) => {
    const left = a.row[sort.column];
    const right = b.row[sort.column];
    const comparison = typeof left === "number" && typeof right === "number"
      ? left - right : String(left ?? "").localeCompare(String(right ?? ""), undefined, { numeric: true });
    return sort.reverse ? -comparison : comparison;
  });
  return <div className="table-container" ref={frame}>
    <div className="table-tools">
      {searching && <input type="search" aria-label="Search table" placeholder="Search table" value={search}
        autoFocus onChange={(event) => setSearch(event.target.value)} />}
      <button type="button" title="Search table" aria-label="Search table" aria-expanded={searching} onClick={() => {
        if (searching) setSearch("");
        setSearching(!searching);
      }}><span aria-hidden="true" className="material-symbols-rounded">search</span></button>
      <button type="button" title="Download table" aria-label="Download table"
        onClick={() => saveTable(data.columns, rows.map(({ row }) => row), "table.csv")}>
        <span aria-hidden="true" className="material-symbols-rounded">download</span>
      </button>
      {document.fullscreenEnabled && <button type="button" title="Expand table" aria-label="Expand table"
        onClick={() => (document.fullscreenElement ? document.exitFullscreen() : frame.current.requestFullscreen()).catch(() => {})}>
        <span aria-hidden="true" className="material-symbols-rounded">fullscreen</span>
      </button>}
    </div>
    <div className="table-frame" data-testid="stDataFrame" tabIndex={0}
    style={{ maxHeight: Number.isFinite(block.height) ? block.height : 402 }}>
    <table><thead><tr>{data.columns.map((name, column) => {
      const sorted = sort?.column === column;
      return <th key={column} aria-sort={sorted ? (sort.reverse ? "descending" : "ascending") : "none"}>
        <button type="button" onClick={() => setSort({ column, reverse: sorted && !sort.reverse })}>
          {data.config[name]?.label || name}{sorted && (sort.reverse ? " ▾" : " ▴")}
        </button>
      </th>;
    })}</tr></thead>
      <tbody>{rows.map(({ row, position }) => <tr key={position}>{row.map((value, column) => {
        const key = `row${position}_col${column - data.padding}`;
        const options = data.config[data.columns[column]];
        const progress = options?.type_config?.type === "progress" && typeof value === "number";
        const range = options?.type_config;
        return <td key={column} style={styleObject(data.styles[key] ?? {})}>
          {progress && <progress value={Math.max(0, value - (range.min_value ?? 0))}
            max={(range.max_value ?? 1) - (range.min_value ?? 0)} />}
          {options?.type_config?.format ? cellText(value, options) : data.display[key] ?? cellText(value, options)}
        </td>;
      })}</tr>)}</tbody>
    </table>
    </div>
  </div>;
}

function Download({ block, filters }) {
  if (!block.bindings) return <a className="button" href={block.url} download={block.name}>{block.label}</a>;
  async function save() {
    const table = await readJson(block.table);
    const rows = filteredRows(table, block.bindings, filters).map(({ row }) => row);
    saveTable(table.columns, rows, block.name);
  }
  return <button type="button" onClick={save}>{block.label}</button>;
}

function Chart({ block }) {
  const element = useRef(null);
  const [data, error] = useJson(block.url);
  const [renderError, setRenderError] = useState("");
  useEffect(() => {
    if (!data) return;
    const target = element.current;
    let dispose;
    let active = true;
    async function render() {
      if (block.engine === "plotly") {
        const { default: Plotly } = await import("plotly.js-dist-min");
        if (!active) return;
        await Plotly.newPlot(target, structuredClone(data.data), structuredClone(data.layout), { responsive: true });
        dispose = () => Plotly.purge(target);
      } else {
        const { default: embed } = await import("vega-embed");
        if (!active) return;
        const result = await embed(target, data, { actions: false });
        dispose = result.finalize;
      }
      if (!active) dispose?.();
    }
    render().catch((reason) => { if (active) setRenderError(reason.message); });
    return () => { active = false; dispose?.(); };
  }, [block.engine, data]);
  return <>{(error || renderError) && <p role="alert">{error || renderError}</p>}<div className="chart" ref={element} /></>;
}

function Tabs({ items, props }) {
  const [selected, setSelected] = useState(0);
  const id = useId();
  return <div><div className="tabs" role="tablist">{items.map((tab, index) =>
    <button type="button" key={index} id={`${id}-tab-${index}`} role="tab" aria-selected={selected === index}
      aria-controls={`${id}-panel-${index}`} onClick={() => setSelected(index)}>{tab.label}</button>)}</div>
    {items.map((tab, index) => <div key={index} id={`${id}-panel-${index}`} role="tabpanel"
      aria-labelledby={`${id}-tab-${index}`} hidden={selected !== index}><Blocks items={tab.items} {...props} /></div>)}
  </div>;
}

function HeadToHead({ block }) {
  const { teams, data: url } = block.configuration;
  const [first, setFirst] = useState(teams[0]);
  const [second, setSecond] = useState(teams[1]);
  const [selected, setSelected] = useState(null);
  const [data, error] = useJson(url);
  const options = teams.filter((team) => team !== first);
  const other = options.includes(second) ? second : options[0];
  const compare = (event) => { event.preventDefault(); setSelected([first, other]); };
  const rows = data && selected ? data.rows.filter((row) =>
    selected.includes(row[1]) && selected.includes(row[4])).slice(0, 10) : [];
  const counts = { [selected?.[0]]: 0, [selected?.[1]]: 0, Draws: 0 };
  for (const row of rows) counts[row[5] === "D" ? "Draws" : row[row[5] === "H" ? 1 : 4]]++;
  return <>
    <form onSubmit={compare}>
      <div className="columns" style={{ "--columns": "minmax(0,1fr) minmax(0,1fr)" }}>
        <label className="field">Team 1<select value={first} onChange={(event) => {
          setFirst(event.target.value);
          setSelected(null);
        }}>{teams.map((team) => <option key={team}>{team}</option>)}</select></label>
        <label className="field">Team 2<select value={other} onChange={(event) => {
          setSecond(event.target.value);
          setSelected(null);
        }}>{options.map((team) => <option key={team}>{team}</option>)}</select></label>
      </div>
      <button type="submit" disabled={!data || !other}>{block.label}</button>
    </form>
    {error && <p role="alert">{error}</p>}
    {selected && (rows.length ? <>
      <div className="columns" style={{ "--columns": "repeat(3,minmax(0,1fr))" }}>
        {[[`${selected[0]} Wins`, counts[selected[0]]], ["Draws", counts.Draws], [`${selected[1]} Wins`, counts[selected[1]]]]
          .map(([label, count]) => <div key={label} data-testid="stMetric">
            <div data-testid="stMetricLabel">{label}</div><div data-testid="stMetricValue">{count}</div>
          </div>)}
      </div>
      <div className="table-frame"><table><thead><tr>{data.columns.map((column) => <th key={column}>{column}</th>)}</tr></thead>
        <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) =>
          <td key={column}>{column === 0 ? String(cell).slice(0, 10) : cell}</td>)}</tr>)}</tbody>
      </table></div>
    </> : <p className="message info">No recorded meetings between {selected[0]} and {selected[1]}.</p>)}
  </>;
}

function FilteredContent({ block, props }) {
  const [data] = useJson(block.data.table);
  if (!data) return null;
  const rows = filteredRows(data, block.data.bindings, props.filters);
  if (block.kind === "raw-summary") {
    const teams = new Set(rows.map(({ row }) => row[data.columns.indexOf("HomeTeam")]));
    return <Markdown text={`**${rows.length.toLocaleString()} matches** · ${teams.size} teams`} />;
  }
  const home = data.columns.indexOf("HomeTeam");
  const away = data.columns.indexOf("AwayTeam");
  return <details open={block.expanded || undefined}><summary>{block.label}</summary>
    <Blocks items={block.items.filter((item) => item.kind !== "caption" ||
      rows.some(({ row }) => item.text.startsWith(`**${row[home]} vs ${row[away]}:**`)))} {...props} />
  </details>;
}

function Block({ block, props }) {
  const children = () => <Blocks items={block.items} {...props} />;
  if (block.data) return <FilteredContent block={block} props={props} />;
  switch (block.kind) {
    case "style": return <style>{block.text}</style>;
    case "title": return <h1>{block.text}</h1>;
    case "header": return <h3>{block.text}</h3>;
    case "countdown": return <Countdown block={block} />;
    case "caption": return <Markdown caption text={block.text} />;
    case "markdown": return <Markdown text={block.text} html={block.html} bindings={block.bindings} filters={props.filters} />;
    case "code": return <pre>{block.text}</pre>;
    case "raw-summary": return <Markdown text={block.text} />;
    case "head-to-head": return <HeadToHead block={block} />;
    case "message": return <div className={`message ${block.level}`} role={block.level === "error" ? "alert" : undefined}><Markdown text={block.text} /></div>;
    case "divider": return <hr />;
    case "expander": {
      // Older published snapshots still include the retired odds refresh.
      if (block.items.some((item) => item.kind === "refresh")) return null;
      return <details open={block.expanded || undefined}><summary>{block.label}</summary>{children()}</details>;
    }
    case "container": return <div className={block.border ? "bordered" : undefined}>{children()}</div>;
    case "column": return <div className="column">{children()}</div>;
    case "columns": return <div className="columns" style={{ "--columns": block.sizes.map((size) => `minmax(0,${size}fr)`).join(" "), alignItems: block.alignment }}>{children()}</div>;
    case "tabs": return <Tabs items={block.items} props={props} />;
    case "metric": return <div data-testid="stMetric"><div data-testid="stMetricLabel">{block.label}</div>
      <div data-testid="stMetricValue">{block.value}</div>{block.delta != null && <div>{block.delta}</div>}</div>;
    case "range": return <label className="field">{block.label}<input type="range" min={block.min} max={block.max}
      step={block.step} value={block.value} disabled /></label>;
    case "choice": return <Choice control={block.control} choices={props.choices} choose={props.choose} />;
    case "filter": return <Filter block={block} value={props.filters[block.id] ?? props.query.get(block.query) ?? block.value} setFilter={props.setFilter} />;
    case "theme": return <button type="button" onClick={props.toggleTheme}>{block.label}</button>;
    case "refresh": return null;
    case "image": return <figure data-testid="stImage"><img src={block.url} alt={block.alt} width={block.width ?? undefined} />
      {block.caption && <figcaption>{block.caption}</figcaption>}</figure>;
    case "table": return <Table block={block} filters={props.filters} />;
    case "download": return <Download block={block} filters={props.filters} />;
    case "chart": return <Chart block={block} />;
    default: throw new Error(`Unknown page element ${block.kind}`);
  }
}

export function Blocks({ items, ...props }) {
  return items.map((block, index) => <Block key={`${index}-${block.kind}`} block={block} props={props} />);
}
