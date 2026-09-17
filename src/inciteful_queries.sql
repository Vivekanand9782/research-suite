-- paper_agent/src/inciteful_queries.sql
--
-- SQL templates run against the per-graph SQLite database that Inciteful
-- builds when you POST to /query?ids[]=… Each query is loaded by
-- inciteful_api._load_sql_templates() and {placeholder}-substituted.
--
-- Schema (from https://help.inciteful.xyz/power-users):
--   papers(paper_id INT, doi TEXT, authors TEXT, title TEXT,
--          published_year INT, journal TEXT, volume TEXT,
--          num_authors INT, num_citing INT, num_cited_by INT,
--          distance INT, page_rank REAL, adamic_adar REAL, cocite REAL)
--   title_search('boolean Porter-stemmed query')  -- BM25 over titles
--   title_terms(term TEXT, doc_count INT)
--
-- distance semantics for multi-seed (synthetic node 0) graphs:
--   0  = the synthetic "fake node" Inciteful creates for multi-seed input
--   1  = your seed papers
--   2+ = papers cited by / citing the seeds (the discovery candidates)
--
-- Substitutions provided by inciteful_api.fetch_recommendations:
--   {min_distance_clause} -> "p.distance >= 1" (single-seed) or "p.distance >= 2" (multi-seed)
--   {min_year_clause}     -> "AND p.published_year >= 2018"  or  ""
--   {keyword_clause}      -> "AND p.paper_id IN (SELECT paper_id FROM title_search('…'))"
--                            or "" (sanitized via sanitize_keyword_query)
--   {limit}               -> integer row cap

-- @name: similar
-- @description: Top recommendations across the corpus, ranked by native
--               Inciteful similarity: Adamic/Adar + co-citation.
SELECT p.paper_id,
       p.doi,
       p.authors,
       p.title,
       p.published_year,
       p.journal,
       p.num_cited_by,
       p.adamic_adar,
       p.cocite,
       p.page_rank,
       (p.adamic_adar + COALESCE(p.cocite, 0)) AS similarity
FROM   papers p
WHERE  {min_distance_clause}
  AND  (p.adamic_adar > 0 OR p.cocite > 0)
  {min_year_clause}
  {keyword_clause}
ORDER  BY similarity DESC, p.page_rank DESC
LIMIT  {limit};


-- @name: important
-- @description: Foundational / influential papers in the local graph
--               (PageRank). Tends to surface older classics that any review
--               in this area should cite — papers your bib may have missed.
SELECT p.paper_id,
       p.doi,
       p.authors,
       p.title,
       p.published_year,
       p.journal,
       p.num_cited_by,
       p.adamic_adar,
       p.cocite,
       p.page_rank
FROM   papers p
WHERE  {min_distance_clause}
  AND  p.page_rank > 0
  {min_year_clause}
  {keyword_clause}
ORDER  BY p.page_rank DESC
LIMIT  {limit};


-- @name: bridge
-- @description: Cross-seed co-citation (Salton index). Papers co-cited by
--               many of your seeds simultaneously — typically the latest
--               reviews / syntheses that tie multiple threads together.
SELECT p.paper_id,
       p.doi,
       p.authors,
       p.title,
       p.published_year,
       p.journal,
       p.num_cited_by,
       p.adamic_adar,
       p.cocite,
       p.page_rank
FROM   papers p
WHERE  {min_distance_clause}
  AND  p.cocite > 0
  {min_year_clause}
  {keyword_clause}
ORDER  BY p.cocite DESC
LIMIT  {limit};


-- @name: review
-- @description: High out-degree papers (extensive bibliographies) serving
--               as comprehensive reviews or meta-syntheses in the domain.
SELECT p.paper_id,
       p.doi,
       p.authors,
       p.title,
       p.published_year,
       p.journal,
       p.num_cited_by,
       p.num_citing,
       p.adamic_adar,
       p.cocite,
       p.page_rank
FROM   papers p
WHERE  {min_distance_clause}
  AND  p.num_citing > 0
  {min_year_clause}
  {keyword_clause}
ORDER  BY p.num_citing DESC
LIMIT  {limit};


-- @name: recent
-- @description: Recent frontier papers published within the last 3 years,
--               ordered by citation velocity and graph importance.
SELECT p.paper_id,
       p.doi,
       p.authors,
       p.title,
       p.published_year,
       p.journal,
       p.num_cited_by,
       p.adamic_adar,
       p.cocite,
       p.page_rank,
       (p.adamic_adar + COALESCE(p.cocite, 0)) AS similarity
FROM   papers p
WHERE  {min_distance_clause}
  AND  p.published_year >= strftime('%Y', 'now') - 3
  {min_year_clause}
  {keyword_clause}
ORDER  BY similarity DESC, p.page_rank DESC
LIMIT  {limit};
