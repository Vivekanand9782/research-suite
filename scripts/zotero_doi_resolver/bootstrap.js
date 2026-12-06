/* global Zotero */
"use strict";

const ENDPOINT_PATH = "/antigravity/resolve-doi";
const ADDON_NAME = "antigravity-doi-resolver";
const ADDON_VERSION = "1.2.1";
const BIBTEX_TRANSLATOR_ID = "9cb70025-a888-4a29-a210-93ec52da40d4";
const UPPERCASE_SUBTITLES_RE = /^apa($|-)|^academy-of-management($|-)|^(freshwater-science)/;
const MAX_CUSTOM_CSL_BYTES = 2 * 1024 * 1024;

const STYLE_ALIASES = {
  apa: "apa",
  apa7: "apa",
  apa7th: "apa",
  "apa-7": "apa",
  "apa-7th": "apa",
  "apa-7th-edition": "apa",
  apa6th: "apa-6th-edition",
  "apa-6th": "apa-6th-edition",
  chicago: "chicago-author-date",
  harvard: "harvard-cite-them-right",
};

function cleanDOI(raw) {
  let doi = String(raw || "").trim();
  try {
    doi = decodeURIComponent(doi);
  } catch (_e) {
    // Keep raw string when input contains literal percent signs.
  }
  doi = doi
    .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
    .replace(/^doi:\s*/i, "")
    .trim()
    .replace(/^["'[\s]+/, "")
    .replace(/[.,;\]"'\s]+$/, "");
  while (doi.startsWith("(") && doi.endsWith(")")) {
    doi = doi.slice(1, -1).trim();
  }
  while (doi.endsWith(")") && doi.split(")").length > doi.split("(").length) {
    doi = doi.slice(0, -1);
  }
  return doi
    .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
    .replace(/^doi:\s*/i, "")
    .trim();
}

function jsonResponse(status, payload) {
  return [status, "application/json; charset=utf-8", JSON.stringify(payload)];
}

async function findLibraryItemByDOI(doi) {
  const target = doi.toLowerCase();
  const rows = await Zotero.DB.queryAsync(
    `SELECT i.itemID, idv.value AS doi
     FROM items i
     JOIN itemData id ON i.itemID = id.itemID
     JOIN itemDataValues idv ON id.valueID = idv.valueID
     JOIN fields f ON id.fieldID = f.fieldID
     WHERE f.fieldName = 'DOI'
       AND i.itemID NOT IN (SELECT itemID FROM deletedItems)
       AND LOWER(idv.value) LIKE ?`,
    [`%${target}%`]
  );
  for (const row of rows || []) {
    if (cleanDOI(row.doi).toLowerCase() !== target) {
      continue;
    }
    const item = await Zotero.Items.getAsync(row.itemID);
    if (item && item.isRegularItem() && !item.deleted) {
      return item;
    }
  }
  return null;
}

async function translateByDOI(doi) {
  const target = doi.toLowerCase();
  const translate = new Zotero.Translate.Search();
  translate.setIdentifier({ DOI: doi });
  const translators = await translate.getTranslators();
  if (!translators || !translators.length) {
    return { item: null, mismatch: false };
  }
  translate.setTranslator(translators);
  let rawItems;
  try {
    rawItems = await translate.translate({
      libraryID: false,
      saveAttachments: false,
    });
  } catch (_e) {
    return { item: null, mismatch: false };
  }
  if (!Array.isArray(rawItems) || !rawItems.length) {
    return { item: null, mismatch: false };
  }

  let sawMismatch = false;
  let doiLessFallback = null;
  for (const candidate of rawItems) {
    if (!candidate || typeof candidate !== "object") {
      continue;
    }
    if (candidate.DOI) {
      if (cleanDOI(candidate.DOI).toLowerCase() === target) {
        return { item: candidate, mismatch: false };
      }
      sawMismatch = true;
    } else if (!doiLessFallback && candidate.title && Array.isArray(candidate.creators) && candidate.creators.length) {
      doiLessFallback = candidate;
    }
  }

  if (doiLessFallback) {
    doiLessFallback.DOI = doi;
    return { item: doiLessFallback, mismatch: false };
  }
  return { item: null, mismatch: sawMismatch };
}

async function resolveStyle(styleArg) {
  const requested = String(styleArg || "apa").trim();
  const normalized = STYLE_ALIASES[requested.toLowerCase()] || requested;
  let style = Zotero.Styles.get(normalized);
  if (!style && !normalized.includes(":")) {
    style = Zotero.Styles.get("http://www.zotero.org/styles/" + normalized);
  }
  if (!style) {
    const styleURL = normalized.includes("://")
      ? normalized
      : "https://www.zotero.org/styles/" + encodeURIComponent(normalized);
    const { styleID } = await Zotero.Styles.install({ url: styleURL }, styleURL, true);
    style = styleID ? Zotero.Styles.get(styleID) : null;
  }
  if (!style) {
    throw new Error(`Unable to load CSL style '${requested}'`);
  }
  return style;
}

function renderWithCiteproc(cslItems, styleObj, requestedLocale, customXml = "") {
  let effectiveLocale = requestedLocale || Zotero.locale || "en-US";
  let overrideLocale = false;
  let xml = "";
  let uppercaseSubtitles = false;

  if (customXml) {
    xml = customXml;
    const idMatch = customXml.match(/<id>([^<]+)<\/id>/i);
    const shortMatch = idMatch ? idMatch[1].trim().match(/\/?([^/]+)$/) : null;
    uppercaseSubtitles = Boolean(shortMatch && UPPERCASE_SUBTITLES_RE.test(shortMatch[1]));
  } else {
    let xmlSource = styleObj;
    if (styleObj.source) {
      const parentStyle = Zotero.Styles.get(styleObj.source);
      if (!parentStyle) {
        throw new Error(`Dependent style parent '${styleObj.source}' is not installed`);
      }
      xmlSource = parentStyle;
      if (styleObj.locale) {
        overrideLocale = true;
        effectiveLocale = styleObj.locale;
      }
    }

    const shortMatch = String(xmlSource.styleID || "").match(/\/?([^/]+)$/);
    uppercaseSubtitles = Boolean(shortMatch && UPPERCASE_SUBTITLES_RE.test(shortMatch[1]));

    xml = xmlSource.getXML();
    if (typeof xmlSource._eventToEventTitle === "function") {
      xml = xmlSource._eventToEventTitle(xml);
    }
  }

  const itemMap = {};
  const itemsForCsl = (Array.isArray(cslItems) ? cslItems : [cslItems]).map((cslItem, i) => {
    const item = Object.assign({}, cslItem, { id: `antigravity-item-${i + 1}` });
    itemMap[item.id] = item;
    return item;
  });
  const sys = {
    retrieveItem(id) {
      return itemMap[String(id)] || null;
    },
    retrieveLocale(lang) {
      return Zotero.Cite.Locale.get(lang) || Zotero.Cite.Locale.get("en-US");
    },
    getAbbreviation: Zotero.Cite.getAbbreviation,
    uppercase_subtitles: uppercaseSubtitles,
  };

  const engine = new Zotero.CiteProc.CSL.Engine(sys, xml, effectiveLocale, overrideLocale);
  engine.setOutputFormat("text");
  if (engine.opt && engine.opt.development_extensions) {
    engine.opt.development_extensions.parse_names = false;
  }
  engine.updateItems(itemsForCsl.map((it) => it.id));

  const bib = engine.makeBibliography();
  const bibliography = bib && Array.isArray(bib[1])
    ? bib[1].map((entry) => String(entry).replace(/\s+/g, " ").trim())
    : [];
  const reference = bibliography.join("\n");

  const clusterItems = itemsForCsl.map((it) => ({ id: it.id }));
  const inTextParenthetical = engine
    .previewCitationCluster({ citationItems: clusterItems, properties: {} }, [], [], "text")
    .replace(/\s+/g, " ")
    .trim();

  const firstItemId = itemsForCsl[0].id;
  let inTextNarrative = "";
  if (inTextParenthetical && !/^(?:\[\d+\]|\(\d+\)|\d+)$/.test(inTextParenthetical)) {
    try {
      const authorOnly = engine
        .previewCitationCluster(
          { citationItems: [{ id: firstItemId, "author-only": true }], properties: {} },
          [],
          [],
          "text"
        )
        .replace(/\s+/g, " ")
        .trim();
      const suppressAuthor = engine
        .previewCitationCluster(
          { citationItems: [{ id: firstItemId, "suppress-author": true }], properties: {} },
          [],
          [],
          "text"
        )
        .replace(/\s+/g, " ")
        .trim();
      if (authorOnly && suppressAuthor && authorOnly !== inTextParenthetical) {
        inTextNarrative = `${authorOnly} ${suppressAuthor}`.replace(/\s+/g, " ").trim();
      }
    } catch (_e) {
      inTextNarrative = "";
    }
  }

  return {
    locale: effectiveLocale,
    reference,
    bibliography,
    in_text_parenthetical: inTextParenthetical,
    in_text_narrative: inTextNarrative,
  };
}

const GIVEN_SUFFIX_ONLY_RE = /^[^,]+,\s*(?:Jr\.?|Sr\.?|II|III|IV|V|Ph\.?D\.?|M\.?D\.?)$/i;
const CORRUPT_TEXT_FIELDS = ["title", "container-title", "page", "volume", "publisher"];

function isCorruptedGivenName(given) {
  const value = String(given || "").trim();
  if (!value) {
    return false;
  }
  if (value.startsWith(",") || /\bet\s+al\.?/i.test(value) || value.includes("...") || value.includes("\u2026")) {
    return true;
  }
  return value.includes(",") && !GIVEN_SUFFIX_ONLY_RE.test(value);
}

// Local library rows can hold jammed author strings, publisher noise, and merged reference text.
function isLibraryItemCorrupted(cslItem) {
  if (!cslItem || typeof cslItem !== "object") {
    return true;
  }
  for (const role of ["author", "editor"]) {
    const people = Array.isArray(cslItem[role]) ? cslItem[role] : [];
    if (people.some((person) => person && isCorruptedGivenName(person.given))) {
      return true;
    }
  }
  for (const field of CORRUPT_TEXT_FIELDS) {
    const value = cslItem[field];
    if (typeof value === "string" && (/\bPortico\b/i.test(value) || /&amp;/i.test(value))) {
      return true;
    }
  }
  const volume = String(cslItem.volume == null ? "" : cslItem.volume).trim();
  if (/^\d+\([^)]+\)$/.test(volume)) {
    return true;
  }
  const page = String(cslItem.page == null ? "" : cslItem.page).trim();
  return page.length > 40 || /\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)/.test(page);
}

async function findCleanLibraryItem(doi) {
  const libraryItem = await findLibraryItemByDOI(doi);
  if (!libraryItem) {
    return null;
  }
  const candidateCsl = Zotero.Utilities.Item.itemToCSLJSON(libraryItem);
  if (isLibraryItemCorrupted(candidateCsl)) {
    Zotero.debug(`${ADDON_NAME}: rejected corrupted library record for ${doi}; falling back to translators`);
    return null;
  }
  return libraryItem;
}

function exportBibTeXFromItem(zoteroItem) {
  return new Promise((resolve) => {
    try {
      const translation = new Zotero.Translate.Export();
      translation.setItems([zoteroItem]);
      translation.setTranslator(BIBTEX_TRANSLATOR_ID);
      translation.setHandler("done", () => resolve((translation.string || "").trim()));
      translation.setHandler("error", () => resolve(""));
      translation.translate();
    } catch (_e) {
      resolve("");
    }
  });
}

class ResolveDOIEndpoint {
  constructor() {
    this.supportedMethods = ["GET", "POST"];
    this.supportedDataTypes = ["application/json"];
    this.allowRequestsFromUnsafeWebContent = false;
  }

  async init(requestData) {
    if (requestData.headers && requestData.headers.origin) {
      return jsonResponse(403, { ok: false, error: "Cross-origin requests are forbidden" });
    }

    const params = requestData.searchParams;
    const body = requestData.data && typeof requestData.data === "object" ? requestData.data : {};
    const ping = params.get("ping") || body.ping;
    if (ping) {
      return jsonResponse(200, {
        ok: true,
        addon: ADDON_NAME,
        version: ADDON_VERSION,
        zotero_version: Zotero.version,
        default_style: "apa7th",
        supports_custom_csl: true,
        supports_clusters: true,
      });
    }

    const rawDoi = body.doi || params.get("doi") || "";
    const rawDois = Array.isArray(body.dois) ? body.dois : (params.getAll("doi").length > 1 ? params.getAll("doi") : null);
    const styleArg = body.style || params.get("style") || "apa7th";
    const localeArg = body.locale || params.get("locale") || "en-US";
    const customCslXml = typeof body.csl_xml === "string" ? body.csl_xml.trim() : "";
    if (customCslXml) {
      if (customCslXml.length > MAX_CUSTOM_CSL_BYTES || !/<style\b/i.test(customCslXml) || !/<\/style>/i.test(customCslXml)) {
        return jsonResponse(400, { ok: false, error: "Invalid custom CSL XML payload" });
      }
    }
    if (rawDois) {
      const dois = [];
      for (const raw of rawDois) {
        const cleaned = cleanDOI(raw);
        if (!/^10\.\d{4,9}\/\S+$/i.test(cleaned)) {
          return jsonResponse(400, { ok: false, error: "Invalid DOI syntax", doi: cleaned });
        }
        dois.push(cleaned);
      }
      if (!dois.length) {
        return jsonResponse(400, { ok: false, error: "Empty dois list" });
      }
      if (dois.length > 50) {
        return jsonResponse(400, { ok: false, error: "Too many DOIs (max 50 per cluster)" });
      }

      const results = [];
      const cslItems = [];
      const errors = [];
      for (const doi of dois) {
        const libraryItem = await findCleanLibraryItem(doi);
        let source = "";
        let cslItem = null;
        let bibtex = "";
        if (libraryItem) {
          source = "zotero_library";
          cslItem = Zotero.Utilities.Item.itemToCSLJSON(libraryItem);
          bibtex = await exportBibTeXFromItem(libraryItem);
        } else {
          const translated = await translateByDOI(doi);
          if (translated.mismatch) {
            errors.push({ doi, error: "Zotero translator returned a mismatched DOI", status: 422 });
            continue;
          }
          if (!translated.item) {
            errors.push({ doi, error: "DOI not found in local Zotero library or Zotero translators", status: 404 });
            continue;
          }
          source = "zotero_translate";
          cslItem = Zotero.Utilities.Item.itemToCSLJSON(translated.item);
        }
        if (!cslItem.DOI) {
          cslItem.DOI = doi;
        }
        results.push({ doi, source, csl_json: cslItem, bibtex });
        cslItems.push(cslItem);
      }

      if (!cslItems.length) {
        return jsonResponse(404, { ok: false, error: "No DOIs resolved", errors });
      }

      let styleObj = null;
      if (!customCslXml) {
        try {
          styleObj = await resolveStyle(styleArg);
        } catch (e) {
          return jsonResponse(400, { ok: false, error: String(e && e.message ? e.message : e) });
        }
      }

      let rendered;
      try {
        rendered = renderWithCiteproc(cslItems, styleObj, localeArg, customCslXml);
      } catch (e) {
        return jsonResponse(500, { ok: false, error: `CSL rendering failed: ${e}` });
      }

      for (let i = 0; i < results.length; i++) {
        results[i].reference = rendered.bibliography[i] || "";
      }
      return jsonResponse(200, {
        ok: true,
        results,
        errors,
        style: styleArg,
        custom_csl: Boolean(customCslXml),
        locale: rendered.locale,
        cluster_parenthetical: rendered.in_text_parenthetical,
        bibliography: rendered.bibliography,
      });
    }

    const doi = cleanDOI(rawDoi);
    if (!/^10\.\d{4,9}\/\S+$/i.test(doi)) {
      return jsonResponse(400, { ok: false, error: "Invalid DOI syntax", doi });
    }

    let source = "";
    let cslItem = null;
    let bibtex = "";

    const libraryItem = await findCleanLibraryItem(doi);
    if (libraryItem) {
      source = "zotero_library";
      cslItem = Zotero.Utilities.Item.itemToCSLJSON(libraryItem);
      bibtex = await exportBibTeXFromItem(libraryItem);
    } else {
      const translated = await translateByDOI(doi);
      if (translated.mismatch) {
        return jsonResponse(422, {
          ok: false,
          error: "Zotero translator returned a mismatched DOI",
          doi,
        });
      }
      if (!translated.item) {
        return jsonResponse(404, {
          ok: false,
          error: "DOI not found in local Zotero library or Zotero translators",
          doi,
        });
      }
      source = "zotero_translate";
      cslItem = Zotero.Utilities.Item.itemToCSLJSON(translated.item);
    }

    if (!cslItem.DOI) {
      cslItem.DOI = doi;
    }

    let styleObj = null;
    if (!customCslXml) {
      try {
        styleObj = await resolveStyle(styleArg);
      } catch (e) {
        return jsonResponse(400, { ok: false, error: String(e && e.message ? e.message : e), doi });
      }
    }

    let rendered;
    try {
      rendered = renderWithCiteproc([cslItem], styleObj, localeArg, customCslXml);
    } catch (e) {
      return jsonResponse(500, { ok: false, error: `CSL rendering failed: ${e}`, doi });
    }

    return jsonResponse(200, {
      ok: true,
      doi,
      source,
      style: styleArg,
      custom_csl: Boolean(customCslXml),
      locale: rendered.locale,
      csl_json: cslItem,
      in_text_parenthetical: rendered.in_text_parenthetical,
      in_text_narrative: rendered.in_text_narrative,
      reference: rendered.reference,
      bibtex,
    });
  }
}

function install() {}
function uninstall() {}

function startup() {
  Zotero.Server.Endpoints[ENDPOINT_PATH] = ResolveDOIEndpoint;
  Zotero.debug(`${ADDON_NAME} ${ADDON_VERSION}: registered ${ENDPOINT_PATH}`);
}

function shutdown() {
  if (Zotero.Server && Zotero.Server.Endpoints && Zotero.Server.Endpoints[ENDPOINT_PATH] === ResolveDOIEndpoint) {
    delete Zotero.Server.Endpoints[ENDPOINT_PATH];
  }
}
