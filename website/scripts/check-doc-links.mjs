#!/usr/bin/env node
// Zero-dependency documentation link / route parity checker for KGE-LANG.
//
// Modes (combinable):
//   --source            Scan website/docs/**/*.md local links (incl. images),
//                       enforce the docs/ boundary and target existence, and
//                       run the zh/en route + navigation parity checks.
//   --parity            Run only the zh/en route and navigation parity checks.
//   --site [dir]        Scan built HTML under `dir` (default: website/site),
//                       resolve href/src against the /kge-lang/ Pages base,
//                       and fail on out-of-tree or missing local targets.
//
// Requires only Node.js built-ins; runs on Node 20 and Node 22.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const websiteDir = path.resolve(scriptDir, '..');
const repoRoot = path.resolve(websiteDir, '..');
const docsDir = path.join(websiteDir, 'docs');
const defaultSiteDir = path.join(websiteDir, 'site');

const PUBLISH_PREFIX = '/kge-lang/';
const LOCALES = ['en', 'zh'];
const DEFAULT_LOCALE = 'en';

// Language-only markdown routes are allowed only when explicitly listed here
// with a reason. Route keys use posix separators, e.g. 'guides/extra' or
// 'scenarios/' for a directory index.
const LANGUAGE_ONLY_ROUTES = {
  zh: new Set([]),
  en: new Set([]),
};

const args = process.argv.slice(2);
const runSource = args.includes('--source');
const runParityOnly = args.includes('--parity') && !runSource;
const siteFlagIndex = args.indexOf('--site');
const runSite = siteFlagIndex !== -1;
let siteDir = defaultSiteDir;
if (runSite && args[siteFlagIndex + 1] && !args[siteFlagIndex + 1].startsWith('--')) {
  siteDir = path.resolve(process.cwd(), args[siteFlagIndex + 1]);
}

if (!runSource && !runParityOnly && !runSite) {
  process.stdout.write(
    'Usage: node scripts/check-doc-links.mjs [--source] [--parity] [--site <dir>]\n',
  );
  process.exit(2);
}

const failures = [];
const note = (check, file, message) => failures.push({ check, file, message });

function walkFiles(dir, ext) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  const stack = [dir];
  while (stack.length) {
    const cur = stack.pop();
    for (const entry of fs.readdirSync(cur, { withFileTypes: true })) {
      const abs = path.join(cur, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === 'node_modules' || entry.name.startsWith('.')) continue;
        stack.push(abs);
      } else if (!ext || entry.name.endsWith(ext)) {
        out.push(abs);
      }
    }
  }
  return out.sort();
}

function toPosix(p) {
  return p.split(path.sep).join('/');
}

// Remove fenced code blocks and inline code so code samples cannot be parsed
// as markdown links. Line count is preserved by blanking fenced lines.
function stripMarkdownCode(markdown) {
  const lines = markdown.split('\n');
  const kept = [];
  let fence = null; // { char, len }
  for (const line of lines) {
    const open = /^(\s*)(`{3,}|~{3,})/.exec(line);
    if (!fence && open) {
      fence = { char: open[2][0], len: open[2].length };
      kept.push('');
      continue;
    }
    if (fence) {
      const trimmed = line.trim();
      const closeRe = new RegExp(`^${fence.char}{${fence.len},}\\s*$`);
      if (closeRe.test(trimmed)) fence = null;
      kept.push('');
      continue;
    }
    kept.push(line.replace(/`+[^`\n]*?`+/g, ''));
  }
  return kept.join('\n');
}

const LINK_RE = /(!?)\[([^\]\n]*)\]\(\s*<?([^)\s>]+)>?(?:\s+[^)]*)?\)/g;

function extractLinks(markdown) {
  const stripped = stripMarkdownCode(markdown);
  const links = [];
  const lines = stripped.split('\n');
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    LINK_RE.lastIndex = 0;
    let m;
    while ((m = LINK_RE.exec(line)) !== null) {
      links.push({ line: i + 1, isImage: m[1] === '!', text: m[2], dest: m[3] });
    }
  }
  return links;
}

function githubSlugify(text, seen) {
  let slug = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\s-]/gu, '')
    .trim()
    .replace(/\s+/g, '-');
  if (seen.has(slug)) {
    let n = 1;
    while (seen.has(`${slug}-${n}`)) n += 1;
    slug = `${slug}-${n}`;
  }
  seen.add(slug);
  return slug;
}

function extractHeadingSlugs(markdown) {
  const stripped = stripMarkdownCode(markdown);
  const slugs = new Set();
  const seen = new Set();
  for (const line of stripped.split('\n')) {
    const m = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(line);
    if (m) slugs.add(githubSlugify(m[2].replace(/\[([^\]]*)\]\([^)]*\)/g, '$1'), seen));
  }
  return slugs;
}

const IGNORED_SCHEMES = new Set(['http:', 'https:', 'mailto:', 'tel:', 'data:', 'ftp:']);

function isIgnoredDestination(dest) {
  if (!dest) return true;
  if (dest.startsWith('#')) return true;
  if (dest.startsWith('//')) return true;
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(dest);
  if (scheme) {
    // Any URI scheme (http/https/mailto/tel/data/...) is not a local file.
    return true;
  }
  return false;
}

function splitDest(dest) {
  const hashIndex = dest.indexOf('#');
  const queryIndex = dest.indexOf('?');
  let pathPart = dest;
  let anchor = '';
  if (hashIndex !== -1) {
    pathPart = dest.slice(0, hashIndex);
    anchor = decodeURIComponent(dest.slice(hashIndex + 1));
  } else if (queryIndex !== -1) {
    pathPart = dest.slice(0, queryIndex);
  }
  return { pathPart, anchor };
}

// Candidate on-disk locations for a logical markdown route/path.
function markdownCandidates(baseDir, logicalPath) {
  const clean = decodeURIComponent(logicalPath).replace(/\/+$/, '');
  const abs = path.resolve(baseDir, clean || '.');
  return [
    abs,
    `${abs}.md`,
    path.join(abs, 'index.md'),
  ];
}

function resolveMarkdownTarget(baseDir, logicalPath) {
  for (const candidate of markdownCandidates(baseDir, logicalPath)) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
    if (fs.existsSync(candidate) && fs.statSync(candidate).isDirectory()) {
      const index = path.join(candidate, 'index.md');
      if (fs.existsSync(index)) return index;
    }
  }
  return null;
}

function resolvePublishedSourcePath(pathname) {
  // Map a /kge-lang/... published URL back to website/docs/<locale>/...
  let p = pathname;
  if (p === PUBLISH_PREFIX.slice(0, -1) || p === PUBLISH_PREFIX) return { locale: DEFAULT_LOCALE, logical: '' };
  if (p.startsWith(PUBLISH_PREFIX)) p = p.slice(PUBLISH_PREFIX.length);
  const firstSlash = p.indexOf('/');
  const first = firstSlash === -1 ? p : p.slice(0, firstSlash);
  let locale = DEFAULT_LOCALE;
  let logical = p;
  if (LOCALES.includes(first)) {
    locale = first;
    logical = firstSlash === -1 ? '' : p.slice(firstSlash + 1);
  }
  return { locale, logical };
}

let sourceFilesScanned = 0;
let sourceLinksChecked = 0;

function checkSourceTree() {
  const mdFiles = walkFiles(docsDir, '.md');
  sourceFilesScanned = mdFiles.length;
  for (const file of mdFiles) {
    const markdown = fs.readFileSync(file, 'utf8');
    const ownHeadings = extractHeadingSlugs(markdown);
    const relFile = toPosix(path.relative(websiteDir, file));
    for (const link of extractLinks(markdown)) {
      sourceLinksChecked += 1;
      const where = `${relFile}:${link.line}`;
      const dest = link.dest.trim();
      if (isIgnoredDestination(dest)) continue;
      const { pathPart, anchor } = splitDest(dest);

      let targetMd = null;
      let outOfBounds = false;

      if (dest.startsWith('/')) {
        // Root-relative published URL: only the project Pages base is allowed.
        if (!dest.startsWith(PUBLISH_PREFIX)) {
          note('source-root-base', where, `root-relative link must start with ${PUBLISH_PREFIX}: ${dest}`);
          continue;
        }
        const { locale, logical } = resolvePublishedSourcePath(pathPart);
        if (locale === 'en' && pathPart.startsWith(`${PUBLISH_PREFIX}en/`)) {
          note('source-locale-prefix', where, `default locale "en" is published at the site root, not /en/: ${dest}`);
          continue;
        }
        targetMd = resolveMarkdownTarget(path.join(docsDir, locale), logical);
        if (!targetMd) {
          note('source-missing-route', where, `root-relative route has no source page: ${dest}`);
          continue;
        }
      } else if (pathPart === '') {
        // Pure anchor on the same document.
        if (anchor && !ownHeadings.has(anchor)) {
          note('source-bad-anchor', where, `anchor #${anchor} not found in ${relFile}`);
        }
        continue;
      } else {
        const resolved = path.resolve(path.dirname(file), decodeURIComponent(pathPart));
        const relToDocs = path.relative(docsDir, resolved);
        if (relToDocs.startsWith('..') || path.isAbsolute(relToDocs)) outOfBounds = true;
        if (outOfBounds) {
          note(
            'source-out-of-bounds',
            where,
            `relative link escapes website/docs (published site cannot include it): ${dest} -> ${toPosix(path.relative(repoRoot, resolved))}`,
          );
          continue;
        }
        targetMd = resolveMarkdownTarget(path.dirname(file), pathPart);
        if (!targetMd) {
          note('source-missing-target', where, `relative link target does not exist in source tree: ${dest}`);
          continue;
        }
      }

      if (anchor && targetMd) {
        const headings = path.resolve(targetMd) === path.resolve(file)
          ? ownHeadings
          : extractHeadingSlugs(fs.readFileSync(targetMd, 'utf8'));
        if (!headings.has(anchor)) {
          note('source-bad-anchor', where, `anchor #${anchor} not found in ${toPosix(path.relative(websiteDir, targetMd))} (${dest})`);
        }
      }
    }
  }
}

function mdRouteSet(locale) {
  const dir = path.join(docsDir, locale);
  const routes = new Set();
  for (const file of walkFiles(dir, '.md')) {
    const rel = toPosix(path.relative(dir, file));
    if (rel === 'index.md') routes.add('');
    else if (rel.endsWith('/index.md')) routes.add(rel.slice(0, -'index.md'.length));
    else routes.add(rel.slice(0, -'.md'.length));
  }
  return routes;
}

function navPathSet(navFile) {
  const abs = path.isAbsolute(navFile) ? navFile : path.join(docsDir, navFile);
  const raw = JSON.parse(fs.readFileSync(abs, 'utf8'));
  const paths = [];
  const walk = (items) => {
    for (const item of items || []) {
      if (typeof item.path === 'string' && item.path.startsWith('/') && !item.path.startsWith('//')) {
        paths.push(item.path);
      }
      if (Array.isArray(item.children)) walk(item.children);
    }
  };
  walk(raw);
  return paths;
}

function normalizeNavPath(navPath) {
  if (navPath === '/') return '';
  return navPath.replace(/^\/+/, '').replace(/\/+$/, '');
}

function checkParity() {
  const zhRoutes = mdRouteSet('zh');
  const enRoutes = mdRouteSet('en');
  const onlyZh = [...zhRoutes].filter((r) => !enRoutes.has(r) && !LANGUAGE_ONLY_ROUTES.zh.has(r));
  const onlyEn = [...enRoutes].filter((r) => !zhRoutes.has(r) && !LANGUAGE_ONLY_ROUTES.en.has(r));
  for (const r of onlyZh) note('parity-route', 'website/docs/zh', `route missing in en: ${r || '(home)'}`);
  for (const r of onlyEn) note('parity-route', 'website/docs/en', `route missing in zh: ${r || '(home)'}`);

  const zhNav = navPathSet(path.join('zh', 'navigation.json'));
  const enNav = navPathSet(path.join('en', 'navigation.json'));
  const config = JSON.parse(fs.readFileSync(path.join(websiteDir, 'docmd.config.json'), 'utf8'));
  const configPaths = [];
  const collect = (items) => {
    for (const item of items || []) {
      if (typeof item.path === 'string' && item.path.startsWith('/') && !item.path.startsWith('//')) {
        configPaths.push(item.path);
      }
      if (Array.isArray(item.children)) collect(item.children);
    }
  };
  collect(config.navigation);

  const zhSet = new Set(zhNav);
  const enSet = new Set(enNav);
  const configSet = new Set(configPaths);
  for (const p of zhSet) {
    if (!enSet.has(p)) note('parity-nav', 'website/docs/zh/navigation.json', `path missing in en navigation: ${p}`);
    if (!configSet.has(p)) note('parity-nav', 'website/docs/zh/navigation.json', `path missing in docmd.config.json navigation: ${p}`);
    const route = normalizeNavPath(p);
    if (!resolveMarkdownTarget(path.join(docsDir, 'zh'), route)) {
      note('parity-nav-target', 'website/docs/zh/navigation.json', `nav path has no zh source page: ${p}`);
    }
  }
  for (const p of enSet) {
    if (!zhSet.has(p)) note('parity-nav', 'website/docs/en/navigation.json', `path missing in zh navigation: ${p}`);
    if (!configSet.has(p)) note('parity-nav', 'website/docs/en/navigation.json', `path missing in docmd.config.json navigation: ${p}`);
    const route = normalizeNavPath(p);
    if (!resolveMarkdownTarget(path.join(docsDir, 'en'), route)) {
      note('parity-nav-target', 'website/docs/en/navigation.json', `nav path has no en source page: ${p}`);
    }
  }
  for (const p of configSet) {
    if (!enSet.has(p)) note('parity-nav', 'website/docmd.config.json', `config path missing in en navigation.json: ${p}`);
  }
  return { zhRoutes: zhRoutes.size, enRoutes: enRoutes.size, navPaths: zhNav.length };
}

let siteFilesScanned = 0;
let siteUrlsChecked = 0;

const HTML_URL_RE = /\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')/gi;

function siteCandidates(urlPathname) {
  let rel = decodeURIComponent(urlPathname);
  if (rel.startsWith(PUBLISH_PREFIX)) rel = rel.slice(PUBLISH_PREFIX.length);
  rel = rel.replace(/^\/+/, '');
  if (urlPathname.endsWith('/')) {
    return [path.join(siteDir, rel, 'index.html')];
  }
  if (path.extname(rel)) return [path.join(siteDir, rel)];
  return [
    path.join(siteDir, rel),
    path.join(siteDir, `${rel}.html`),
    path.join(siteDir, rel, 'index.html'),
  ];
}

function checkSite() {
  const htmlFiles = walkFiles(siteDir, '.html');
  if (htmlFiles.length === 0) {
    note('site-missing', path.relative(process.cwd(), siteDir) || siteDir, 'no HTML files found; run `npm run build` first');
    return;
  }
  siteFilesScanned = htmlFiles.length;
  for (const file of htmlFiles) {
    const html = fs.readFileSync(file, 'utf8');
    const relHtml = toPosix(path.relative(siteDir, file));
    const docDir = path.posix.dirname(relHtml);
    const baseHref = `http://docs.local${PUBLISH_PREFIX}${docDir === '.' ? '' : `${docDir}/`}`;
    HTML_URL_RE.lastIndex = 0;
    let m;
    while ((m = HTML_URL_RE.exec(html)) !== null) {
      const raw = (m[1] ?? m[2] ?? '').trim();
      if (!raw || raw.startsWith('#')) continue;
      let u;
      try {
        u = new URL(raw, baseHref);
      } catch {
        continue;
      }
      if (u.protocol !== 'http:' && u.protocol !== 'https:') continue;
      if (u.host !== 'docs.local') continue; // external absolute URL
      siteUrlsChecked += 1;
      const pathname = u.pathname;
      if (!pathname.startsWith(PUBLISH_PREFIX)) {
        note(
          'site-out-of-base',
          relHtml,
          `URL escapes the ${PUBLISH_PREFIX} Pages base: ${raw} (resolved ${pathname})`,
        );
        continue;
      }
      const candidates = siteCandidates(pathname);
      const inside = candidates.every((c) => {
        const rel = path.relative(siteDir, c);
        return rel && !rel.startsWith('..') && !path.isAbsolute(rel);
      });
      if (!inside) {
        note('site-out-of-tree', relHtml, `resolved path is outside site dir: ${raw} -> ${candidates[0]}`);
        continue;
      }
      if (!candidates.some((c) => fs.existsSync(c) && fs.statSync(c).isFile())) {
        note('site-missing-file', relHtml, `broken local URL: ${raw} (tried ${candidates.map((c) => toPosix(path.relative(siteDir, c))).join(', ')})`);
      }
    }
  }
}

let parityStats = null;
if (runSource) checkSourceTree();
if (runSource || runParityOnly) parityStats = checkParity();
if (runSite) checkSite();

if (failures.length) {
  process.stderr.write(`\nDoc link/parity check failed with ${failures.length} problem(s):\n\n`);
  for (const f of failures) {
    process.stderr.write(`- [${f.check}] ${f.file}\n    ${f.message}\n`);
  }
  process.exit(1);
}

const parts = [];
if (runSource) parts.push(`source: ${sourceFilesScanned} markdown files, ${sourceLinksChecked} local links checked`);
if (parityStats) parts.push(`parity: ${parityStats.zhRoutes} zh routes / ${parityStats.enRoutes} en routes, ${parityStats.navPaths} nav paths aligned`);
if (runSite) parts.push(`site: ${siteFilesScanned} HTML files, ${siteUrlsChecked} local href/src URLs checked`);
process.stdout.write(`Doc link/parity check OK — ${parts.join('; ')}.\n`);
