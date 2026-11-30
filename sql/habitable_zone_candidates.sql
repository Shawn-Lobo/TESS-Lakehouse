SELECT 
    pl_name AS planet_name,
    hostname AS host_star,
    disc_facility AS discovery_facility,
    disc_year,
    ROUND(pl_rade, 2) AS earth_radii,
    ROUND(pl_eqt, 0) AS equilibrium_temp_k,
    ROUND(sy_dist * 3.26156, 1) AS distance_light_years
FROM tess_lakehouse_catalog.exoplanets
WHERE is_habitable_candidate = true
  AND sy_dist IS NOT NULL
ORDER BY distance_light_years ASC
LIMIT 20;
 