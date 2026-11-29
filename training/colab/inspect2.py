import glob, os, subprocess
D = '/content/data'
def sh(c): print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[:3000])
print('## rdd yaml / classes'); sh(f'find {D}/rdd2022_kg -maxdepth 3 \( -name "*.yaml" -o -name "*.txt" -o -name "*.names" \) -not -path "*/labels/*" | head; ls {D}/rdd2022_kg/RDD_SPLIT/train; ls {D}/rdd2022_kg/RDD_SPLIT/train/images | sed "s/_[0-9]*\..*//" | sort | uniq -c')
print('## rscd_10 sample names per class'); sh(f'for c in 0 1 2 3 4 5 6 7 8 9; do echo $c $(ls {D}/rscd_10/train/$c | head -2); done')
print('## rscd_1m classes'); sh(f'ls "{D}/rscd_1m/RSCD dataset-1million/train" | tr "\n" " "; echo; for c in $(ls "{D}/rscd_1m/RSCD dataset-1million/train"); do echo -n "$c:$(ls "{D}/rscd_1m/RSCD dataset-1million/train/$c" | wc -l) "; done')
print('## skoltech tsv'); sh(f'ls -la {D}/skoltech_winter/skoltech_annotations/*/ {D}/skoltech_winter/skoltech_1239_right/skoltech_1239_right/*.tsv; head -c 1500 $(ls {D}/skoltech_winter/skoltech_annotations/*/*.tsv | head -1); echo; head -c 600 $(ls {D}/skoltech_winter/skoltech_1239_right/skoltech_1239_right/*.tsv | head -1)')
print('## snow_covered_roads'); sh(f'ls {D}/snow_covered_roads/dataset/train; for c in $(ls {D}/snow_covered_roads/dataset/train); do echo -n "$c:$(ls {D}/snow_covered_roads/dataset/train/$c | wc -l) "; done; echo; head -60 {D}/snow_covered_roads/README.md')
print('## pothole_seg'); sh(f'ls -la {D}/pothole_seg/data; cat {D}/pothole_seg/README.dataset.txt | head -20')
print('## winter_road_yolo pc?'); sh(f'cat {D}/winter_road_yolo/*.yaml; ls {D}/winter_road_yolo')
print('## roadobstacle'); sh(f'ls {D}/roadanomaly21/RoadObstacle21/images | head -3; ls {D}/roadanomaly21/RoadObstacle21/images | wc -l; cat {D}/roadanomaly21/RoadObstacle21/*.txt | head -20')
