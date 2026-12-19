WITH scores AS (
 SELECT design,model,count(*) AS folds,sum(rows) AS observations,
 avg(rmse) AS mean_score,min(rmse) AS best,max(rmse) AS worst
 FROM folds GROUP BY design,model
)
SELECT design,model,folds,observations,round(mean_score,6) AS mean_fold_rmse,
 round(best,6) AS min_fold,round(worst,6) AS max_fold,
 round(100*(1-mean_score / max(CASE WHEN model='Log mean' THEN mean_score END)
 OVER (PARTITION BY design)),2) AS reduction_pct
FROM scores ORDER BY design,model;
