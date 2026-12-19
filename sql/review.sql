-- Each source is an independent partition of the same listings. Never sum them together.
CREATE VIEW analysis AS
SELECT 'Product' AS lens,room,stay,size,room||' · '||stay||' · '||size AS label,
       n,price_sum,ref_sum,sum_sq,high20,low20,high30,low30,high50,low50 FROM segments
UNION ALL
SELECT 'Geography','All','All','All',area,n,price_sum,ref_sum,sum_sq,high20,low20,high30,low30,high50,low50 FROM areas;

CREATE VIEW review AS
WITH queues AS (
 SELECT a.*, threshold,
 CASE threshold WHEN 20 THEN high20 WHEN 30 THEN high30 ELSE high50 END AS above,
 CASE threshold WHEN 20 THEN low20 WHEN 30 THEN low30 ELSE low50 END AS below
 FROM analysis a CROSS JOIN (SELECT 20 AS threshold UNION ALL SELECT 30 UNION ALL SELECT 50)
)
SELECT lens,room,stay,size,label,n,threshold,above,below,above+below AS flags,
 round(100.0*(above+below)/n,2) AS rate,
 round(price_sum/n,2) AS mean_posted,round(ref_sum/n,2) AS mean_reference,
 round(root(sum_sq/n),5) AS log_rmse,
 CASE WHEN n<50 THEN 'Small sample' WHEN room='Other' OR label='Other neighbourhoods' THEN 'Pooled' ELSE 'Review' END AS status
FROM queues ORDER BY lens,threshold,flags DESC,label;
