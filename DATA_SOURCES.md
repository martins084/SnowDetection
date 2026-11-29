# Data sources and attribution

## Third-party data in this repository

| Files | Source | Licence |
|---|---|---|
| `data/routes.json`, `data/stops.json` | Rīgas satiksme public transport timetables (GTFS), [data.gov.lv](https://data.gov.lv/dati/lv/dataset/marsrutu-saraksti-rigas-satiksme-sabiedriskajam-transportam) | CC0 1.0 |
| `data/street_raster.json` | Derived from © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/); this derived database is shared under the same licence |
| `data/historical_events.json` | Weather data by [Open-Meteo.com](https://open-meteo.com/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Map tiles shown in the dashboard (loaded at runtime) | © OpenStreetMap contributors | ODbL 1.0 |

## Sample photos (`web/samples/`)

All from Wikimedia Commons, resized for the demo. Licences as listed on each file page.

| File | Original | Author | Licence |
|---|---|---|---|
| `web/samples/icy_footway_glare.jpg` | [2016-12-17 08 19 22 Pavement coated in glaze ice from freezing rain on Weather Service Road in Sterling, Loudoun County, Virginia.jpg](https://commons.wikimedia.org/wiki/File:2016-12-17_08_19_22_Pavement_coated_in_glaze_ice_from_freezing_rain_on_Weather_Service_Road_in_Sterling,_Loudoun_County,_Virginia.jpg) | Famartin | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| `web/samples/riga_tram_snow.jpg` | [Winter 2010 - panoramio (45).jpg](https://commons.wikimedia.org/wiki/File:Winter_2010_-_panoramio_(45).jpg) | Dmitrijs Purgalvis | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `web/samples/bus_stop_snow.jpg` | [Bus Stop in the Snow.jpg](https://commons.wikimedia.org/wiki/File:Bus_Stop_in_the_Snow.jpg) | Visitor7 | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| `web/samples/slush_parked_cars.jpg` | [Sidewalk in March (12975257203).jpg](https://commons.wikimedia.org/wiki/File:Sidewalk_in_March_(12975257203).jpg) | Steve from Wasaga Beach, Ontario, Canada | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| `web/samples/snowbank_sidewalk.jpg` | [After the snowblower (4335648062).jpg](https://commons.wikimedia.org/wiki/File:After_the_snowblower_(4335648062).jpg) | William F. Yurasko from Alexandria | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| `web/samples/pothole_wet_pavement.jpg` | [A pothole in Dilova Street in Kyiv.jpg](https://commons.wikimedia.org/wiki/File:A_pothole_in_Dilova_Street_in_Kyiv.jpg) | Роман Рябенко | [CC0](http://creativecommons.org/publicdomain/zero/1.0/deed.en) |
| `web/samples/fallen_branch_debris.jpg` | [9 enero 2021, gran nevada en Madrid por la tormerta Filomena, calle Circonita.jpg](https://commons.wikimedia.org/wiki/File:9_enero_2021,_gran_nevada_en_Madrid_por_la_tormerta_Filomena,_calle_Circonita.jpg) | Malopez 21 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |
| `web/samples/sidewalk_snowplow.jpg` | [New York City Sanitation snow plow clearing sidewalk on 8th and 23rd Street.jpg](https://commons.wikimedia.org/wiki/File:New_York_City_Sanitation_snow_plow_clearing_sidewalk_on_8th_and_23rd_Street.jpg) | Tzim78 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0) |

## Not included

- **Trained model weights** (`models/**/*.onnx`): about 460 MB, and trained partly on research-licensed datasets. See `models/README.md` and `training/datasets.yaml`.
- **Training and review images**: from research-licensed datasets (e.g. the Skoltech winter-roads dataset), which can't be redistributed. Without them, the dashboard's evidence card shows no camera photo.
- **Contractor GIS data**: the Hagberg sidewalk layer is not public, so it is not included. The app works without it.
