-- Amazon Athena (Trino/Presto SQL) Discovery Query
-- Purpose: Rank unconfirmed TESS Planet Candidates (PC) in the Habitable Zone
--          and flag multi-planet systems with already-confirmed inner planets.

WITH confirmed_host_summary AS (
    SELECT
        tic_id,
        MAX(hostname) AS host_star_name,
        COUNT(DISTINCT pl_name) AS confirmed_planet_count,
        MIN(pl_orbper) AS shortest_confirmed_period_days
    FROM tess_lakehouse_db.confirmed_planets
    WHERE tic_id IS NOT NULL
      AND tic_id <> 'nan'
    GROUP BY tic_id
),

unconfirmed_hz_candidates AS (
    SELECT
        t.toi,
        t.tic_id,
        t.planet_class,
        t.is_rocky_candidate,
        ROUND(t.pl_rade, 2) AS radius_earth,
        ROUND(t.pl_orbper, 2) AS orbital_period_days,
        ROUND(t.pl_insol, 3) AS insolation_flux_earth,
        ROUND(t.pl_eqt, 0) AS equilibrium_temp_k,
        ROUND(t.st_teff, 0) AS host_teff_k,
        ROUND(t.st_rad, 2) AS host_radius_solar,
        ROUND(t.sy_dist, 1) AS distance_parsecs,
        ROUND(t.earth_similarity_index, 3) AS esi_score,
        COALESCE(c.confirmed_planet_count, 0) AS known_sibling_planets,
        c.host_star_name
    FROM tess_lakehouse_db.tess_candidates t
    LEFT JOIN confirmed_host_summary c
        ON t.tic_id = c.tic_id
    WHERE t.is_unconfirmed_pc = TRUE
      AND t.is_habitable_zone = TRUE
      AND t.earth_similarity_index IS NOT NULL
)

SELECT
    DENSE_RANK() OVER (
        ORDER BY
            (CASE WHEN known_sibling_planets > 0 THEN 1 ELSE 0 END) DESC,
            esi_score DESC,
            distance_parsecs ASC
    ) AS follow_up_priority_rank,
    toi,
    tic_id,
    host_star_name,
    known_sibling_planets,
    planet_class,
    is_rocky_candidate,
    radius_earth,
    orbital_period_days,
    insolation_flux_earth,
    equilibrium_temp_k,
    host_teff_k,
    distance_parsecs,
    esi_score
FROM unconfirmed_hz_candidates
ORDER BY follow_up_priority_rank ASC
LIMIT 25;
