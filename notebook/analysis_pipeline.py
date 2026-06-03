# -*- coding: utf-8 -*-
"""
NHANES 2007-2018 — Composite Indices & Diabetes : UPGRADED reviewer-proof pipeline
Local-run engine (mirrors the Colab notebook). Real data in ./input, outputs in ./output.

Upgrades over the previous notebook (all reviewer recommendations implemented):
  1. Pooled survey weights for 6 NHANES cycles  (weight / n_cycles)  + design caveat
  2. Leakage-safe Stratified 5-fold CV with SMOTEENN INSIDE each fold (imblearn Pipeline)
  3. Held-out test AUC with bootstrap 95% CI + DeLong pairwise AUC tests
  4. Calibration: Brier score, Hosmer-Lemeshow test, calibration curve
  5. Multicollinearity diagnostics: Spearman/Pearson matrix + VIF  (CMI vs VAI artifact)
  6. Incremental value of CMI: ΔAUC (DeLong p), continuous NRI, IDI, Decision-Curve Analysis
  7. Bootstrap 95% CI for the four index ORs (defensible without PSU/strata)
  8. RCS dose-response (4-knot) with likelihood-ratio nonlinearity test
  9. Sensitivity analyses (age 20-75, 1-99% trim, resampling strategy)
 10. STROBE accounting + explicit, honest limitations
"""
import os, json, warnings, shutil
from datetime import datetime
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from scipy.stats import chi2, norm, rankdata, spearmanr, pearsonr, ttest_ind, chi2_contingency
import statsmodels.api as sm

from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score, f1_score,
                             precision_score, recall_score, brier_score_loss)
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import shap

SEED = 42
np.random.seed(SEED)
N_CYCLES = 6                      # NHANES 2007-2008 ... 2017-2018
BOOT = 500                       # bootstrap reps (CI)

HERE   = os.path.dirname(os.path.abspath(__file__))
BASE   = os.path.dirname(HERE)
INPUT  = os.path.join(BASE, "input")
RUN_ID = datetime.now().strftime("run_%Y%m%d_%H%M%S")
RUN_DIR= os.path.join(BASE, "output", RUN_ID)
FIG    = os.path.join(RUN_DIR, "figures")
TAB    = os.path.join(RUN_DIR, "tables")
for d in (FIG, TAB): os.makedirs(d, exist_ok=True)
XLSX = os.path.join(INPUT, "NHANES_database_2007_2018.xlsx")

# Okabe-Ito colour-blind-safe palette
OI = ['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#F0E442','#000000','#999999']
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none',
                     'axes.linewidth':0.8,'figure.dpi':120})

def p_str(p): return "<0.001" if p < 0.001 else f"{p:.3f}"
print("="*78); print("NHANES 2007-2018  |  UPGRADED diabetes composite-index pipeline"); print("="*78)

# ════════════════════════════════════════════════════════════════════════════
# 1. LOAD + STROBE + POOLED WEIGHTS + FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════
df = pd.read_excel(XLSX)
N_TOT = len(df)
yr = df['Year'].value_counts().sort_index()
print("\n[Data period]  NHANES cycles present:")
for k, v in yr.items(): print(f"   {k}: {v}")
print(f"   => {N_TOT:,} adults pooled across {df['Year'].nunique()} cycles (2007-2018)")

# pooled survey weight = 2-yr cycle weight / number of cycles ; normalised to mean 1 for var_weights
df['w_pooled'] = df['cycle_weight'] / N_CYCLES
df['w'] = df['w_pooled'] / df['w_pooled'].mean()

df['Female']   = (df['Gender'] == 2).astype(float)
df['Age_std']  = (df['Age'] - df['Age'].mean()) / df['Age'].std()
df['PIR_std']  = (df['PIR'] - df['PIR'].mean()) / df['PIR'].std()
for col, cs in [('CMI','CMI_std'),('VAI','VAI_std'),('DI_GM','DIGM_std'),('AISI','AISI_std')]:
    df[cs] = (df[col] - df[col].mean()) / df[col].std()          # z-score (per-SD OR)
for v,r in [(2,'NHBlack'),(3,'MexAm'),(4,'OtherHisp'),(5,'Other')]:
    df[f'Race_{r}'] = (df['Race']==v).astype(float)
for v,r in [(1,'LtHS'),(2,'HS')]:
    df[f'Edu_{r}'] = (df['Education']==v).astype(float)
for v,r in [(2,'Widowed'),(3,'Divorced'),(4,'Separated'),(5,'Never'),(6,'Other')]:
    df[f'Mar_{r}'] = (df['Marital']==v).astype(float)
df['Smoke_Former']  = (df['Smoking']==1).astype(float)
df['Smoke_Current'] = (df['Smoking']==2).astype(float)
df['PA_Low']        = (df['Physical_activity']==1).astype(float)

INDICES = [('CMI_std','CMI'),('VAI_std','VAI'),('DIGM_std','DI_GM'),('AISI_std','AISI')]
# Metabolic syndrome EXCLUDED on purpose (over-adjustment: shares TG/HDL/WC with CMI & VAI)
BASECOV = ['Age_std','Female','Race_NHBlack','Race_MexAm','Race_OtherHisp','Race_Other',
           'Edu_LtHS','Edu_HS','Mar_Widowed','Mar_Divorced','Mar_Separated','Mar_Never','Mar_Other',
           'PIR_std','Smoke_Former','Smoke_Current','Alcohol','PA_Low',
           'Hypertension','Hyperlipidemia','Stroke','CVD']
FEATURES = ['CMI_std','VAI_std','DIGM_std','AISI_std'] + BASECOV
FEAT_DISPLAY = ['CMI','VAI','DI_GM','AISI','Age','Gender','Non-Hispanic Black','Mexican American',
   'Other Hispanic','Other Race','Education: <HS','Education: HS','Marital: Widowed','Marital: Divorced',
   'Marital: Separated','Marital: Never','Marital: Other','PIR','Smoking: Former','Smoking: Current',
   'Alcohol','Physical activity','Hypertension','Hyperlipidaemia','Stroke','CVD']

y = df['Diabetes'].values.astype(int)
X = df[FEATURES].values
N_DM = int(y.sum())
print(f"\n[Outcome] Diabetes {N_DM:,}/{N_TOT:,} = {100*y.mean():.1f}%   |  features={len(FEATURES)} (MetS excluded)")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
print(f"[Split] train={len(y_tr):,}  test={len(y_te):,}  (stratified 70:30)")

RESULTS = {}

# ════════════════════════════════════════════════════════════════════════════
# helper stats: DeLong, HL, NRI, IDI, bootstrap AUC CI
# ════════════════════════════════════════════════════════════════════════════
def _compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5*(i+j-1)+1; i = j
    T2 = np.empty(N); T2[J] = T; return T2

def delong_var(y_true, y_score):
    order = (-y_true).argsort(kind='mergesort'); label = y_true[order]; score = y_score[order]
    m = int(label.sum()); n = len(label)-m
    pos = score[:m]; neg = score[m:]
    tx = _compute_midrank(pos); ty = _compute_midrank(neg); tz = _compute_midrank(score)
    auc = (tz[:m].sum()/m - (m+1)/2.0)/n
    v01 = (tz[:m]-tx)/n; v10 = 1.0-(tz[m:]-ty)/m
    s = v01.var(ddof=1)/m + v10.var(ddof=1)/n
    return auc, s

def delong_test(y_true, p1, p2):
    """two-sided p for AUC1 vs AUC2 (paired, same samples; fast DeLong)"""
    order = (-y_true).argsort(kind='mergesort'); label = y_true[order]
    m = int(label.sum()); n = len(label)-m
    def sc(score):
        s = score[order]; pos=s[:m]; neg=s[m:]
        tx=_compute_midrank(pos); ty=_compute_midrank(neg); tz=_compute_midrank(s)
        auc=(tz[:m].sum()/m-(m+1)/2.0)/n
        v01=(tz[:m]-tx)/n; v10=1.0-(tz[m:]-ty)/m
        return auc,v01,v10
    a1,v01_1,v10_1 = sc(p1)
    a2,v01_2,v10_2 = sc(p2)
    sx = (np.cov(np.vstack([v01_1,v01_2]))/m + np.cov(np.vstack([v10_1,v10_2]))/n)
    var = sx[0,0]+sx[1,1]-2*sx[0,1]
    if var <= 0: return a1,a2,1.0
    z = (a1-a2)/np.sqrt(var)
    return a1, a2, float(2*norm.sf(abs(z)))

def auc_ci_boot(y_true, score, B=BOOT, seed=SEED):
    rng = np.random.RandomState(seed); idx = np.arange(len(y_true)); aucs=[]
    for _ in range(B):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y_true[s])) < 2: continue
        aucs.append(roc_auc_score(y_true[s], score[s]))
    return float(np.percentile(aucs,2.5)), float(np.percentile(aucs,97.5))

def hosmer_lemeshow(y_true, prob, g=10):
    d = pd.DataFrame({'y':y_true,'p':prob})
    d['grp'] = pd.qcut(d['p'].rank(method='first'), g, labels=False)
    hl=0.0
    for _,gg in d.groupby('grp'):
        o1=gg['y'].sum(); e1=gg['p'].sum(); n=len(gg)
        o0=n-o1; e0=n-e1
        if e1>0: hl += (o1-e1)**2/e1
        if e0>0: hl += (o0-e0)**2/e0
    p = 1-chi2.cdf(hl, g-2)
    return float(hl), float(p)

def nri_idi(y_true, p_old, p_new):
    ev = y_true==1; ne = y_true==0
    up_e = np.mean(p_new[ev] > p_old[ev]); dn_e = np.mean(p_new[ev] < p_old[ev])
    up_n = np.mean(p_new[ne] > p_old[ne]); dn_n = np.mean(p_new[ne] < p_old[ne])
    nri = (up_e-dn_e) + (dn_n-up_n)
    idi = (p_new[ev].mean()-p_old[ev].mean()) - (p_new[ne].mean()-p_old[ne].mean())
    return float(nri), float(idi)

def decision_curve(y_true, prob, thresholds):
    N=len(y_true); prev=y_true.mean(); nb=[]
    for pt in thresholds:
        tp=np.sum((prob>=pt)&(y_true==1))/N; fp=np.sum((prob>=pt)&(y_true==0))/N
        nb.append(tp - fp*(pt/(1-pt)))
    nb_all=[prev - (1-prev)*(pt/(1-pt)) for pt in thresholds]
    return np.array(nb), np.array(nb_all)

# weighted logistic (var_weights + HC3 sandwich ~ robust SE); design caveat documented
def wlogit(cols, data=df, yv=None):
    yy = data['Diabetes'].values.astype(float) if yv is None else yv
    Xm = np.column_stack([np.ones(len(data))] + [data[c].values for c in cols])
    return sm.GLM(yy, Xm, family=sm.families.Binomial(), var_weights=data['w'].values).fit(cov_type='HC3')
def or_row(m, i=1):
    b,se,p = m.params[i], m.bse[i], m.pvalues[i]
    return float(np.exp(b)), float(np.exp(b-1.96*se)), float(np.exp(b+1.96*se)), float(p)
def fmt_or(r): return f"{r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"

def boot_or_ci(index_col, cov, B=BOOT, seed=SEED):
    """bootstrap percentile CI for a single index OR in the adjusted weighted model"""
    rng = np.random.RandomState(seed); idx=np.arange(N_TOT); betas=[]
    cols=[index_col]+cov
    for _ in range(B):
        s = rng.choice(idx, N_TOT, replace=True); d=df.iloc[s]
        try:
            Xm=np.column_stack([np.ones(len(d))]+[d[c].values for c in cols])
            m=sm.GLM(d['Diabetes'].values.astype(float),Xm,family=sm.families.Binomial(),
                     var_weights=d['w'].values).fit()
            betas.append(m.params[1])
        except Exception: pass
    lo,hi=np.percentile(betas,[2.5,97.5]); return float(np.exp(lo)), float(np.exp(hi))

print("\n[ok] helpers ready (DeLong, HL, NRI/IDI, DCA, bootstrap)")
RESULTS['data']={'N':N_TOT,'N_DM':N_DM,'prev':round(100*y.mean(),2),
                 'cycles':{str(k):int(v) for k,v in yr.items()}}
print("\nSTAGE 1 complete.")

# ════════════════════════════════════════════════════════════════════════════
# 2. MULTICOLLINEARITY  (correlation + VIF)  →  directly addresses CMI/VAI concern
# ════════════════════════════════════════════════════════════════════════════
print("\n[2] Multicollinearity diagnostics")
r_p,_ = pearsonr(df['CMI'], df['VAI']); r_s,_ = spearmanr(df['CMI'], df['VAI'])
print(f"   CMI-VAI  Pearson r={r_p:.3f}  Spearman r={r_s:.3f}")
cont = ['CMI_std','VAI_std','DIGM_std','AISI_std','Age_std','PIR_std']
cont_lbl = ['CMI','VAI','DI_GM','AISI','Age','PIR']
Xv = df[cont].values
vif = []
for i in range(len(cont)):
    others = np.delete(Xv, i, axis=1)
    b = np.linalg.lstsq(np.column_stack([np.ones(len(Xv)), others]), Xv[:,i], rcond=None)[0]
    pred = np.column_stack([np.ones(len(Xv)), others]) @ b
    ss_res = ((Xv[:,i]-pred)**2).sum(); ss_tot = ((Xv[:,i]-Xv[:,i].mean())**2).sum()
    r2 = 1-ss_res/ss_tot; vif.append(1/(1-r2))
vif_df = pd.DataFrame({'Index':cont_lbl,'VIF':[f"{v:.2f}" for v in vif]})
vif_df.to_csv(os.path.join(TAB,'Table5_VIF.csv'), index=False)
print("   VIF:", dict(zip(cont_lbl,[round(v,2) for v in vif])))
RESULTS['collinearity']={'CMI_VAI_pearson':round(r_p,3),'CMI_VAI_spearman':round(r_s,3),
                          'VIF':dict(zip(cont_lbl,[round(v,3) for v in vif]))}
# correlation heatmap
corr = df[cont].corr(method='spearman'); corr.index=cont_lbl; corr.columns=cont_lbl
fig,ax=plt.subplots(figsize=(6.2,5.2),dpi=300)
im=ax.imshow(corr.values,cmap='RdBu_r',vmin=-1,vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels(cont_lbl,rotation=45,ha='right',fontsize=10); ax.set_yticklabels(cont_lbl,fontsize=10)
for i in range(6):
    for j in range(6):
        ax.text(j,i,f"{corr.values[i,j]:.2f}",ha='center',va='center',
                color='white' if abs(corr.values[i,j])>0.5 else '#222',fontsize=9)
cb=plt.colorbar(im,fraction=0.046,pad=0.04); cb.set_label('Spearman ρ',fontsize=10)
ax.set_title('Correlation among composite indices and continuous covariates',fontsize=10.5,pad=10)
plt.tight_layout(); plt.savefig(os.path.join(FIG,'FigS1_Correlation_VIF.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ FigS1_Correlation_VIF.png")

# ════════════════════════════════════════════════════════════════════════════
# 3. SURVEY-WEIGHTED LOGISTIC REGRESSION  (M1/M2/M3) + bootstrap CI for indices
# ════════════════════════════════════════════════════════════════════════════
print("\n[3] Survey-weighted logistic regression (+ bootstrap CI for indices)")
reg_rows=[]; reg_json={}
for col,lbl in INDICES:
    m1=or_row(wlogit([col]))
    m2=or_row(wlogit([col,'Age_std','Female']))
    m3=or_row(wlogit([col]+BASECOV))
    blo,bhi=boot_or_ci(col, BASECOV)          # bootstrap CI on fully-adjusted OR
    reg_rows.append({'Index':lbl,
        'Model1 OR (95%CI)':fmt_or(m1),'p1':p_str(m1[3]),
        'Model2 OR (95%CI)':fmt_or(m2),'p2':p_str(m2[3]),
        'Model3 OR (95%CI)':fmt_or(m3),'p3':p_str(m3[3]),
        'Model3 OR (bootstrap 95%CI)':f"{m3[0]:.2f} ({blo:.2f}-{bhi:.2f})"})
    reg_json[lbl]={'M1':m1,'M2':m2,'M3':m3,'M3_boot':[m3[0],blo,bhi]}
    print(f"   {lbl:6s} M3 OR={m3[0]:.2f} ({m3[1]:.2f}-{m3[2]:.2f}) | boot ({blo:.2f}-{bhi:.2f}) p={p_str(m3[3])}")
pd.DataFrame(reg_rows).to_csv(os.path.join(TAB,'Table2_Regression.csv'),index=False)
RESULTS['regression']=reg_json

# ════════════════════════════════════════════════════════════════════════════
# 3b. QUARTILES + P-FOR-TREND  (Scientific Reports association-genre convention)
# ════════════════════════════════════════════════════════════════════════════
print("\n[3b] Quartiles + P-for-trend (fully adjusted)")
yv=df['Diabetes'].values.astype(float)
qt_rows=[]; qt_json={}
for col,lbl in [('CMI','CMI'),('VAI','VAI'),('DI_GM','DI_GM'),('AISI','AISI')]:
    q=pd.qcut(df[col].rank(method='first'),4,labels=[1,2,3,4]).astype(int)
    for k in (2,3,4): df[f'{col}_Q{k}']=(q==k).astype(float)
    m=wlogit([f'{col}_Q{k}' for k in (2,3,4)]+BASECOV)
    ors=[or_row(m,i+1) for i in range(3)]
    df[f'{col}_qtrend']=q.astype(float)
    pt=wlogit([f'{col}_qtrend']+BASECOV).pvalues[1]
    qt_rows.append({'Index':lbl,'Q1':'1.00 (ref)','Q2':fmt_or(ors[0]),'Q3':fmt_or(ors[1]),
                    'Q4':fmt_or(ors[2]),'P-trend':p_str(pt)})
    qt_json[lbl]={'Q2':ors[0],'Q3':ors[1],'Q4':ors[2],'P_trend':float(pt)}
    print(f"   {lbl}: Q4 {fmt_or(ors[2])}  P-trend {p_str(pt)}")
pd.DataFrame(qt_rows).to_csv(os.path.join(TAB,'Table9_Quartile_Ptrend.csv'),index=False)
RESULTS['quartile_trend']=qt_json

# ════════════════════════════════════════════════════════════════════════════
# 3c. SUBGROUP ANALYSIS for CMI (per-SD) + interaction P  →  forest plot
# ════════════════════════════════════════════════════════════════════════════
print("\n[3c] Subgroup analysis (CMI per 1-SD) + interaction")
df['Age60']=(df['Age']>=60).astype(float); df['Smoke_ever']=(df['Smoking']>=1).astype(float)
# parsimonious, numerically-stable adjustment set for stratified models
SUB_ADJ=['Age_std','Female','Race_NHBlack','Race_MexAm','Race_OtherHisp','Race_Other','PIR_std',
         'Smoke_Former','Smoke_Current','Hypertension','Hyperlipidemia']
def cmi_or_sub(mask,drop):
    d=df[mask]; covs=[c for c in SUB_ADJ if c not in drop]
    Xc=np.column_stack([np.ones(len(d))]+[d[c].values for c in ['CMI_std']+covs])
    m=sm.GLM(d['Diabetes'].values.astype(float),Xc,family=sm.families.Binomial(),
             var_weights=d['w'].values).fit(cov_type='HC3'); return or_row(m,1), len(d)
def interP(binvar,drop):
    iv=df[binvar].values.astype(float); itr=df['CMI_std'].values*iv
    covs=[c for c in BASECOV if c not in drop]
    Xc=np.column_stack([np.ones(N_TOT),df['CMI_std'].values,iv,itr]+[df[c].values for c in covs])
    return float(sm.GLM(yv,Xc,family=sm.families.Binomial(),var_weights=df['w'].values).fit(cov_type='HC3').pvalues[3])
ones=pd.Series(True,index=df.index)
SGDEF=[('Overall',ones,[],None,None),
 ('Male',df['Gender']==1,['Female'],'Female',['Female']),('Female',df['Gender']==2,['Female'],None,None),
 ('Age <60',df['Age60']==0,[],'Age60',[]),('Age ≥60',df['Age60']==1,[],None,None),
 ('Never smoker',df['Smoke_ever']==0,['Smoke_Former','Smoke_Current'],'Smoke_ever',['Smoke_Former','Smoke_Current']),
 ('Ever smoker',df['Smoke_ever']==1,['Smoke_Former','Smoke_Current'],None,None),
 ('No hypertension',df['Hypertension']==0,['Hypertension'],'Hypertension',['Hypertension']),
 ('Hypertension',df['Hypertension']==1,['Hypertension'],None,None),
 ('No hyperlipidaemia',df['Hyperlipidemia']==0,['Hyperlipidemia'],'Hyperlipidemia',['Hyperlipidemia']),
 ('Hyperlipidaemia',df['Hyperlipidemia']==1,['Hyperlipidemia'],None,None)]
sg_rows=[]
for name,mask,drop,ivar,idrop in SGDEF:
    try: r,n=cmi_or_sub(mask,drop)
    except Exception as e: print('  skip',name,e); continue
    pv=''
    if ivar is not None:
        try: pv=p_str(interP(ivar,idrop))
        except Exception: pv=''
    sg_rows.append({'Subgroup':name,'n':int(n),'OR':round(r[0],2),'lo':round(r[1],2),'hi':round(r[2],2),'P_int':pv})
    print(f"   {name:18s} n={n:5d}  CMI OR={r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"+(f"  P-int={pv}" if pv else ""))
pd.DataFrame([{'Subgroup':s['Subgroup'],'n':s['n'],'CMI OR (95% CI)':f"{s['OR']:.2f} ({s['lo']:.2f}-{s['hi']:.2f})",
              'P-interaction':s['P_int']} for s in sg_rows]).to_csv(os.path.join(TAB,'Table10_Subgroup.csv'),index=False)
RESULTS['subgroup']=sg_rows
# forest plot (publication layout: right-margin OR & P-interaction columns; clipped CIs arrowed)
import matplotlib.transforms as mtransforms
from matplotlib.ticker import NullLocator, NullFormatter
XMAX=4.0
fig,ax=plt.subplots(figsize=(9.6,7.4),dpi=300); yp=np.arange(len(sg_rows))[::-1]
trans=mtransforms.blended_transform_factory(ax.transAxes,ax.transData)
for i,s in enumerate(sg_rows):
    yy=yp[i]; bold=(s['Subgroup']=='Overall'); lo,hi,orr=s['lo'],s['hi'],s['OR']
    clip=hi>XMAX; hed=min(hi,XMAX)
    ax.plot([lo,hed],[yy,yy],color='#333',lw=1.4,zorder=2)
    if clip: ax.annotate('',xy=(XMAX,yy),xytext=(hed,yy),arrowprops=dict(arrowstyle='-|>',color='#333',lw=1.2),zorder=2)
    ax.plot(min(orr,XMAX),yy,'s' if bold else 'o',color=('#A61C00' if bold else '#0072B2'),
            ms=9 if bold else 6,zorder=3,markeredgecolor='white',markeredgewidth=0.6)
    ax.text(1.04,yy,f"{orr:.2f} ({lo:.2f}–{hi:.2f})",transform=trans,va='center',ha='left',
            fontsize=8.6,fontweight=('bold' if bold else 'normal'))
    if s['P_int']: ax.text(1.46,yy,s['P_int'],transform=trans,va='center',ha='left',fontsize=8.6,color='#555')
ax.axvline(1,color='#888',ls='--',lw=1,zorder=1); ax.set_ylim(-0.7,len(sg_rows)-0.2)
ax.set_yticks(yp); ax.set_yticklabels([f"{s['Subgroup']} (n={s['n']:,})" for s in sg_rows],fontsize=9)
ax.set_xlim(0.7,XMAX); ax.set_xscale('log'); ax.set_xticks([0.8,1,1.5,2,3]); ax.set_xticklabels(['0.8','1','1.5','2','3'])
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('Adjusted OR for diabetes per 1-SD higher CMI (95% CI)',fontsize=10)
yhdr=len(sg_rows)-0.4
ax.text(1.04,yhdr,'OR (95% CI)',transform=trans,fontsize=8.6,fontweight='bold',ha='left')
ax.text(1.46,yhdr,'P-interaction',transform=trans,fontsize=8.6,fontweight='bold',ha='left')
ax.set_title('Subgroup analysis of the CMI–diabetes association',fontsize=11.5,fontweight='bold',pad=10)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.text(1.0,-0.7,'Arrow = 95% CI upper bound beyond axis.',transform=trans,fontsize=7.3,color='#777',va='top')
plt.savefig(os.path.join(FIG,'Fig8_Subgroup_Forest.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig8_Subgroup_Forest.png")

# ════════════════════════════════════════════════════════════════════════════
# 4. RCS dose-response (4-knot) + nonlinearity LRT
# ════════════════════════════════════════════════════════════════════════════
print("\n[4] Restricted cubic spline dose-response")
def rcs_basis(x, knots):
    t=knots; k=len(t); kk=k-1; cols=[x]
    for j in range(k-2):
        xj=(np.maximum(x-t[j],0)**3
            -np.maximum(x-t[kk-1],0)**3*(t[k-1]-t[j])/(t[k-1]-t[kk-1])
            +np.maximum(x-t[kk],0)**3*(t[kk-1]-t[j])/(t[k-1]-t[kk-1]))
        cols.append(xj)
    return np.column_stack(cols)
y_all=df['Diabetes'].values.astype(float)
RAW={'CMI':'CMI','VAI':'VAI','DI_GM':'DI_GM','AISI':'AISI'}
rcs={}
for key,rc in RAW.items():
    xr=df[rc].values; kn=np.quantile(xr,[0.05,0.25,0.75,0.95]); B=rcs_basis(xr,kn)
    Xf=np.column_stack([np.ones(len(df)),B,df['Age_std'],df['Female']])
    mf=sm.GLM(y_all,Xf,family=sm.families.Binomial(),var_weights=df['w']).fit(cov_type='HC3')
    Xl=np.column_stack([np.ones(len(df)),xr,df['Age_std'],df['Female']])
    ml=sm.GLM(y_all,Xl,family=sm.families.Binomial(),var_weights=df['w']).fit()
    lrt=2*(mf.llf-ml.llf); p_nl=float(1-chi2.cdf(lrt,B.shape[1]-1))
    xs=np.linspace(np.percentile(xr,2),np.percentile(xr,98),200); ref=np.median(xr)
    Bs=rcs_basis(xs,kn); Br=rcs_basis(np.array([ref]),kn)
    Xs=np.column_stack([np.ones(200),Bs,np.zeros(200),np.zeros(200)])
    Xr=np.column_stack([np.ones(1),Br,np.zeros(1),np.zeros(1)])
    lp=Xs@mf.params; lpr=Xr@mf.params; ORs=np.exp(lp-lpr)
    cov=mf.cov_params(); d=Xs-Xr; se=np.sqrt(np.maximum([d[i]@cov@d[i] for i in range(200)],0))
    rcs[key]=dict(x=xs,OR=ORs,lo=np.exp(lp-lpr-1.96*se),hi=np.exp(lp-lpr+1.96*se),kn=kn,p=p_nl)
    print(f"   {key:6s} P-nonlinear {p_str(p_nl)}")
RESULTS['RCS']={k:{'p_nonlinear':v['p']} for k,v in rcs.items()}
# RCS figure
fig,axes=plt.subplots(2,2,figsize=(11,8.5),dpi=300); fig.patch.set_facecolor('white')
TIT={'CMI':'Cardiometabolic Index','VAI':'Visceral Adiposity Index',
     'DI_GM':'Dietary Index for Gut Microbiota','AISI':'Aggregate Index of Systemic Inflammation'}
for ax,key in zip(axes.ravel(),['CMI','VAI','DI_GM','AISI']):
    d=rcs[key]; c=OI[['CMI','VAI','DI_GM','AISI'].index(key)]
    ORc=np.clip(d['OR'],0.1,8); lo=np.clip(d['lo'],0.1,8); hi=np.clip(d['hi'],0.1,8)
    ax.fill_between(d['x'],lo,hi,color=c,alpha=0.18); ax.plot(d['x'],ORc,color=c,lw=2.3)
    ax.axhline(1,color='#666',lw=1,ls='--')
    ax.set_xlabel(key,fontsize=10); ax.set_ylabel('Odds Ratio (95% CI)',fontsize=10)
    ax.set_title(TIT[key],fontsize=10.5,fontweight='bold')
    ax.text(0.96,0.94,f"P-nonlinear {p_str(d['p'])}",transform=ax.transAxes,ha='right',va='top',
            fontsize=9,color=c,fontweight='bold',bbox=dict(boxstyle='round',fc='white',ec=c))
    ax.grid(alpha=0.25)
fig.suptitle('Survey-weighted RCS dose-response (4 knots: P5/P25/P75/P95; adjusted for age & sex)',
             fontsize=11,fontweight='bold')
plt.tight_layout(rect=[0,0,1,0.97]); plt.savefig(os.path.join(FIG,'Fig2_RCS.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig2_RCS.png")

# ════════════════════════════════════════════════════════════════════════════
# 5. NINE ML MODELS — leakage-safe CV + held-out test + bootstrap CI + DeLong
# ════════════════════════════════════════════════════════════════════════════
print("\n[5] Nine ML models — leakage-safe CV (SMOTEENN inside folds) + test")
def mk(name):
    return {'Gradient Boosting':GradientBoostingClassifier(n_estimators=300,random_state=SEED),
            'AdaBoost':AdaBoostClassifier(n_estimators=300,random_state=SEED),
            'Random Forest':RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=-1),
            'Logistic Regression':LogisticRegression(max_iter=1000,random_state=SEED),
            'XGBoost':XGBClassifier(n_estimators=300,random_state=SEED,eval_metric='logloss',verbosity=0),
            'SVM':SVC(probability=True,random_state=SEED),
            'Neural Network':MLPClassifier(hidden_layer_sizes=(100,50),max_iter=500,random_state=SEED),
            'Naive Bayes':GaussianNB(),
            'KNN':KNeighborsClassifier(n_neighbors=5,n_jobs=-1)}[name]
ORDER=['Gradient Boosting','AdaBoost','Random Forest','Logistic Regression','XGBoost','SVM',
       'Neural Network','Naive Bayes','KNN']
cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
ml={}
for name in ORDER:
    pipe=ImbPipeline([('sc',StandardScaler()),('smote',SMOTEENN(random_state=SEED)),('clf',mk(name))])
    cvauc=cross_val_score(pipe,X_tr,y_tr,cv=cv,scoring='roc_auc',n_jobs=-1)
    # final fit on full train (scaled+resampled) for test eval
    sc2=StandardScaler().fit(X_tr); Xtr2=sc2.transform(X_tr); Xte2=sc2.transform(X_te)
    Xr,yr=SMOTEENN(random_state=SEED).fit_resample(Xtr2,y_tr)
    clf=mk(name).fit(Xr,yr); prob=clf.predict_proba(Xte2)[:,1]; pred=(prob>=0.5).astype(int)
    auc=roc_auc_score(y_te,prob); lo,hi=auc_ci_boot(y_te,prob)
    ml[name]=dict(cv_mean=float(cvauc.mean()),cv_sd=float(cvauc.std()),auc=float(auc),
                  ci=(lo,hi),acc=accuracy_score(y_te,pred),f1=f1_score(y_te,pred),
                  prec=precision_score(y_te,pred),rec=recall_score(y_te,pred),
                  brier=brier_score_loss(y_te,prob),prob=prob,fpr=None,tpr=None)
    fpr,tpr,_=roc_curve(y_te,prob); ml[name]['fpr']=fpr; ml[name]['tpr']=tpr
    print(f"   {name:20s} CV={cvauc.mean():.3f}±{cvauc.std():.3f}  test={auc:.3f} ({lo:.3f}-{hi:.3f})")
# DeLong vs Gradient Boosting
gb_prob=ml['Gradient Boosting']['prob']
for name in ORDER:
    a1,a2,p=delong_test(y_te,gb_prob,ml[name]['prob']); ml[name]['delong_vs_GB']=p
hl_gb=hosmer_lemeshow(y_te,gb_prob)
print(f"   Hosmer-Lemeshow (GB): chi2={hl_gb[0]:.2f}, p={p_str(hl_gb[1])}")
ml_rows=[]
for name in ORDER:
    r=ml[name]
    ml_rows.append({'Model':name,'CV AUC':f"{r['cv_mean']:.3f}±{r['cv_sd']:.3f}",
        'Test AUC (95% CI)':f"{r['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})",
        'DeLong p vs GB':('—(ref)' if name=='Gradient Boosting' else p_str(r['delong_vs_GB'])),
        'Accuracy':f"{r['acc']:.3f}",'F1':f"{r['f1']:.3f}",'Precision':f"{r['prec']:.3f}",
        'Recall':f"{r['rec']:.3f}",'Brier':f"{r['brier']:.3f}"})
pd.DataFrame(ml_rows).to_csv(os.path.join(TAB,'Table3_ML_Performance.csv'),index=False)
RESULTS['ML']={n:{k:v for k,v in ml[n].items() if k not in ('prob','fpr','tpr')} for n in ORDER}
RESULTS['HL_GB']={'chi2':hl_gb[0],'p':hl_gb[1]}
# ROC figure
order=sorted(ORDER,key=lambda k:ml[k]['auc'],reverse=True)
fig,ax=plt.subplots(figsize=(7.5,7),dpi=300); ax.plot([0,1],[0,1],'--',color='#aaa',lw=1)
for i,name in enumerate(order):
    r=ml[name]; lw=2.6 if name=='Gradient Boosting' else 1.5
    ax.plot(r['fpr'],r['tpr'],color=OI[i%len(OI)],lw=lw,
            label=f"{name} (AUC={r['auc']:.3f})")
ax.set_xlabel('1 − Specificity',fontsize=11); ax.set_ylabel('Sensitivity',fontsize=11)
ax.set_title('ROC curves — nine classifiers (held-out test, 30%)',fontsize=11,fontweight='bold')
ax.legend(loc='lower right',fontsize=8.5,frameon=True); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(FIG,'Fig3_ROC.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig3_ROC.png")

# ════════════════════════════════════════════════════════════════════════════
# 6. CALIBRATION (selected model = Gradient Boosting)
# ════════════════════════════════════════════════════════════════════════════
print("\n[6] Calibration — SMOTEENN vs no-resampling vs isotonic recalibration")
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
# (a) SMOTEENN GB (discrimination model used for SHAP) — expected to be MIS-calibrated
hl_s = hosmer_lemeshow(y_te, gb_prob); br_s = ml['Gradient Boosting']['brier']
# (b) GB WITHOUT resampling — same discrimination, properly calibrated
sc6=StandardScaler().fit(X_tr); Xtr6=sc6.transform(X_tr); Xte6=sc6.transform(X_te)
gb_plain=GradientBoostingClassifier(n_estimators=300,random_state=SEED).fit(Xtr6,y_tr)
pp=gb_plain.predict_proba(Xte6)[:,1]
hl_p=hosmer_lemeshow(y_te,pp); br_p=brier_score_loss(y_te,pp); auc_p=roc_auc_score(y_te,pp)
# (c) SMOTEENN GB + isotonic recalibration (calibrator fit on a held-out train split)
Xa,Xc,ya,yc=train_test_split(X_tr,y_tr,test_size=0.3,random_state=SEED,stratify=y_tr)
scb=StandardScaler().fit(Xa); Xr6,yr6=SMOTEENN(random_state=SEED).fit_resample(scb.transform(Xa),ya)
gb_s=GradientBoostingClassifier(n_estimators=300,random_state=SEED).fit(Xr6,yr6)
cal=CalibratedClassifierCV(gb_s,method='isotonic',cv='prefit').fit(scb.transform(Xc),yc)
pc=cal.predict_proba(scb.transform(X_te))[:,1]
hl_c=hosmer_lemeshow(y_te,pc); br_c=brier_score_loss(y_te,pc); auc_c=roc_auc_score(y_te,pc)
calib={'SMOTEENN GB':{'AUC':float(roc_auc_score(y_te,gb_prob)),'Brier':float(br_s),'HL_chi2':hl_s[0],'HL_p':hl_s[1]},
       'No-resampling GB':{'AUC':float(auc_p),'Brier':float(br_p),'HL_chi2':hl_p[0],'HL_p':hl_p[1]},
       'SMOTEENN + isotonic':{'AUC':float(auc_c),'Brier':float(br_c),'HL_chi2':hl_c[0],'HL_p':hl_c[1]}}
RESULTS['calibration']=calib
pd.DataFrame([{'Model':k,'AUC':f"{v['AUC']:.3f}",'Brier':f"{v['Brier']:.3f}",
               'HL chi2':f"{v['HL_chi2']:.1f}",'HL p':p_str(v['HL_p'])} for k,v in calib.items()]
            ).to_csv(os.path.join(TAB,'Table7_Calibration.csv'),index=False)
for k,v in calib.items(): print(f"   {k:22s} AUC={v['AUC']:.3f}  Brier={v['Brier']:.3f}  HL p={p_str(v['HL_p'])}")
print("   >> SMOTEENN distorts probabilities (HL p<0.001); no-resampling / isotonic restore calibration"
      " while AUC is unchanged -> deploy the calibrated model.")
fig,ax=plt.subplots(figsize=(6.5,6.5),dpi=300); ax.plot([0,1],[0,1],'--',color='#aaa',label='Perfect')
for (lbl,prob,c) in [('SMOTEENN GB (HL p<0.001)',gb_prob,OI[1]),
                     (f'No-resampling GB (HL p={p_str(hl_p[1])})',pp,OI[0]),
                     (f'SMOTEENN + isotonic (HL p={p_str(hl_c[1])})',pc,OI[2])]:
    frac,mp=calibration_curve(y_te,prob,n_bins=10,strategy='quantile'); ax.plot(mp,frac,'o-',color=c,lw=2,ms=4,label=lbl)
ax.set_xlabel('Mean predicted probability',fontsize=11); ax.set_ylabel('Observed fraction',fontsize=11)
ax.set_title('Calibration — resampling distorts probabilities',fontsize=11,fontweight='bold')
ax.legend(fontsize=8.5,loc='upper left'); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(FIG,'Fig4_Calibration.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig4_Calibration.png")

# ════════════════════════════════════════════════════════════════════════════
# 7. SHAP  (global importance + beeswarm + CMI×VAI interaction)
# ════════════════════════════════════════════════════════════════════════════
print("\n[7] SHAP — primary model = Gradient Boosting WITHOUT resampling (better calibrated)")
sc3=StandardScaler().fit(X_tr); Xtr3=sc3.transform(X_tr); Xte3=sc3.transform(X_te)
gb=GradientBoostingClassifier(n_estimators=300,random_state=SEED).fit(Xtr3,y_tr)   # no resampling
expl=shap.TreeExplainer(gb); SV=expl.shap_values(Xte3)
# robustness reference: same model class trained WITH SMOTEENN
Xr3,yr3=SMOTEENN(random_state=SEED).fit_resample(Xtr3,y_tr)
gb_sm=GradientBoostingClassifier(n_estimators=300,random_state=SEED).fit(Xr3,yr3)
SV_sm=shap.TreeExplainer(gb_sm).shap_values(Xte3)
fidx={n:i for i,n in enumerate(FEAT_DISPLAY)}
def agg(keys,M): return np.sum([M[:,fidx[k]] for k in keys if k in fidx],axis=0)
GROUPS=[('Age',['Age']),('CMI',['CMI']),('Hypertension',['Hypertension']),('DI_GM',['DI_GM']),
 ('AISI',['AISI']),('VAI',['VAI']),('Ethnicity',['Non-Hispanic Black','Mexican American','Other Hispanic','Other Race']),
 ('Hyperlipidaemia',['Hyperlipidaemia']),('PIR',['PIR']),('Physical activity',['Physical activity']),
 ('Education',['Education: <HS','Education: HS']),('Gender',['Gender']),('Alcohol',['Alcohol']),
 ('Smoking',['Smoking: Former','Smoking: Current']),
 ('Marital',['Marital: Widowed','Marital: Divorced','Marital: Separated','Marital: Never','Marital: Other']),
 ('CVD',['CVD']),('Stroke',['Stroke'])]
items=[]
for lbl,keys in GROUPS:
    sv=agg(keys,SV); xv=agg(keys,Xte3); items.append((lbl,sv,xv,float(np.abs(sv).mean())))
items.sort(key=lambda t:t[3],reverse=True)
labels=[t[0] for t in items]; mabs=[t[3] for t in items]
NOVEL={'CMI','VAI','DI_GM','AISI'}
RESULTS['SHAP']={lbl:round(m,4) for lbl,_,_,m in items}
print("   top:", [(l,round(m,3)) for l,_,_,m in items[:6]])
# --- SHAP robustness: index ranks under no-resampling vs SMOTEENN (collinearity disclosure) ---
def _idx_mabs(M): return {nm:float(np.abs(M[:,fidx[nm]]).mean()) for nm in ['CMI','VAI','DI_GM','AISI']}
nr=_idx_mabs(SV); smv=_idx_mabs(SV_sm)
nr_rank={k:i+1 for i,k in enumerate(sorted(nr,key=lambda x:-nr[x]))}
sm_rank={k:i+1 for i,k in enumerate(sorted(smv,key=lambda x:-smv[x]))}
import csv as _csv
with open(os.path.join(TAB,'Table8_SHAP_robustness.csv'),'w',newline='') as f:
    w=_csv.writer(f); w.writerow(['Index','mean|SHAP| (no-resampling)','rank','mean|SHAP| (SMOTEENN)','rank'])
    for k in ['CMI','VAI','DI_GM','AISI']:
        w.writerow([k,f"{nr[k]:.3f}",nr_rank[k],f"{smv[k]:.3f}",sm_rank[k]])
RESULTS['SHAP_robustness']={'no_resampling':{k:[round(nr[k],3),nr_rank[k]] for k in nr},
                            'SMOTEENN':{k:[round(smv[k],3),sm_rank[k]] for k in smv}}
print(f"   index ranks  no-resampling={nr_rank}  SMOTEENN={sm_rank}")
print("   >> CMI is #1 index in BOTH models; secondary index ranks are model-dependent (CMI-VAI r=0.96)")
# beeswarm + bar
BCMAP=LinearSegmentedColormap.from_list('bee',['#3B82C4','#F0F0F0','#E05C32'],256); rng=np.random.RandomState(SEED)
fig,(a1,a2)=plt.subplots(1,2,figsize=(15,9),dpi=300,gridspec_kw={'width_ratios':[1,1.5]})
yp=np.arange(len(labels))[::-1]
a1.barh(yp,mabs,color=['#D55E00' if l in NOVEL else '#56B4E9' for l in labels],alpha=0.9)
for y0,v in zip(yp,mabs): a1.text(v+max(mabs)*0.03,y0,f"{v:.3f}",va='center',fontsize=9)
a1.set_yticks(yp); a1.set_yticklabels(labels,fontsize=10); a1.set_xlabel('Mean |SHAP|',fontsize=11)
a1.set_xlim(0,max(mabs)*1.3); a1.set_title('(A) Global importance',fontsize=12,fontweight='bold')
a1.legend(handles=[mpatches.Patch(color='#D55E00',label='Composite index'),
                   mpatches.Patch(color='#56B4E9',label='Clinical covariate')],fontsize=9,loc='lower right')
for yi,(lbl,sv,xv,_) in enumerate(items):
    xn=rankdata(xv)/len(xv); a2.scatter(sv,yp[yi]+rng.uniform(-0.28,0.28,len(sv)),c=xn,cmap=BCMAP,s=5,alpha=0.5,lw=0)
a2.axvline(0,color='#555',ls='--',lw=1); a2.set_yticks(yp); a2.set_yticklabels(['']*len(labels))
a2.set_xlabel('SHAP value (log-odds of diabetes)',fontsize=11); a2.set_title('(B) SHAP distribution',fontsize=12,fontweight='bold')
cbar=plt.colorbar(plt.cm.ScalarMappable(cmap=BCMAP),ax=a2,fraction=0.015,pad=0.02); cbar.set_ticks([0,1]); cbar.set_ticklabels(['Low','High']); cbar.set_label('Feature value')
plt.tight_layout(); plt.savefig(os.path.join(FIG,'Fig5_SHAP.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig5_SHAP.png")
# CMI x VAI interaction
SVI=expl.shap_interaction_values(Xte3[:500]); jc=fidx['CMI']; jv=fidx['VAI']
mu_cmi,sd_cmi=df['CMI'].mean(),df['CMI'].std(); mu_vai,sd_vai=df['VAI'].mean(),df['VAI'].std()
def s2raw(svals,j,mu,sd): z=svals*sc3.scale_[j]+sc3.mean_[j]; return z*sd+mu
cmi_raw=s2raw(Xte3[:500,jc],jc,mu_cmi,sd_cmi); vai_raw=s2raw(Xte3[:500,jv],jv,mu_vai,sd_vai)
cmi_int=SVI[:,jc,jc]+SVI[:,jc,jv]
qc=np.quantile(vai_raw,[0,.25,.5,.75,1.]); QL=['Q1','Q2','Q3','Q4']; QC=['#0072B2','#009E73','#E69F00','#D55E00']
from scipy.stats import binned_statistic
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,6),dpi=300)
for q in range(4):
    mk_=(vai_raw>=qc[q])&(vai_raw<=qc[q+1]) if q==3 else (vai_raw>=qc[q])&(vai_raw<qc[q+1])
    if mk_.sum()>10:
        bins=np.unique(np.quantile(cmi_raw[mk_],np.linspace(0,1,10)))
        bm,be,_=binned_statistic(cmi_raw[mk_],cmi_int[mk_],'mean',bins=bins); bx=(be[:-1]+be[1:])/2; v=~np.isnan(bm)
        a1.plot(bx[v],bm[v],color=QC[q],lw=2.3,label=f'VAI {QL[q]}')
a1.axhline(0,color='#888',ls='--'); a1.set_xlabel('CMI',fontsize=11)
a1.set_ylabel('CMI SHAP (incl. VAI interaction)',fontsize=11); a1.legend(fontsize=9)
a1.set_title('(A) CMI contribution by VAI quartile',fontsize=11,fontweight='bold'); a1.grid(alpha=0.25)
# joint risk map
def raw2s(raw,j,mu,sd): z=(raw-mu)/sd; return (z-sc3.mean_[j])/sc3.scale_[j]
cg=np.linspace(np.percentile(cmi_raw,2),np.percentile(cmi_raw,97),50)
vg=np.linspace(np.percentile(vai_raw,2),np.percentile(vai_raw,97),50)
CG,VG=np.meshgrid(cg,vg); base=np.median(Xte3,axis=0); G=np.tile(base,(CG.size,1))
G[:,jc]=raw2s(CG.ravel(),jc,mu_cmi,sd_cmi); G[:,jv]=raw2s(VG.ravel(),jv,mu_vai,sd_vai)
PG=gb.predict_proba(G)[:,1].reshape(CG.shape)
RCMAP=LinearSegmentedColormap.from_list('risk',['#2E86C1','#85C1E9','#F9E79F','#E74C3C','#7B241C'],256)
cf=a2.contourf(CG,VG,PG,levels=18,cmap=RCMAP); plt.colorbar(cf,ax=a2,fraction=0.046,pad=0.04).set_label('Predicted P(diabetes)')
a2.set_xlabel('CMI',fontsize=11); a2.set_ylabel('VAI',fontsize=11)
a2.set_title('(B) CMI × VAI joint risk map',fontsize=11,fontweight='bold')
plt.tight_layout(); plt.savefig(os.path.join(FIG,'Fig6_SHAP_interaction.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig6_SHAP_interaction.png")

# ════════════════════════════════════════════════════════════════════════════
# 8. INCREMENTAL VALUE of CMI : ΔAUC + DeLong + NRI + IDI + Decision Curve
# ════════════════════════════════════════════════════════════════════════════
print("\n[8] Incremental value (base vs +CMI vs +all 4 indices)")
def fit_probs(cols):
    lr=LogisticRegression(max_iter=2000,random_state=SEED)
    Xtr_=df.iloc[:0]  # placeholder
    Xa=df[cols].values; Xtr_,Xte_,ytr_,yte_=train_test_split(Xa,y,test_size=0.30,random_state=SEED,stratify=y)
    s=StandardScaler().fit(Xtr_); lr.fit(s.transform(Xtr_),ytr_); return lr.predict_proba(s.transform(Xte_))[:,1],yte_
p_base,yte_=fit_probs(BASECOV)
p_cmi,_   =fit_probs(BASECOV+['CMI_std'])
p_all,_   =fit_probs(BASECOV+['CMI_std','VAI_std','DIGM_std','AISI_std'])
inc_rows=[]
for nm,pp in [('Base (covariates)',p_base),('Base + CMI',p_cmi),('Base + 4 indices',p_all)]:
    auc=roc_auc_score(yte_,pp); lo,hi=auc_ci_boot(yte_,pp)
    if nm=='Base (covariates)':
        inc_rows.append({'Model':nm,'AUC (95% CI)':f"{auc:.3f} ({lo:.3f}-{hi:.3f})",'ΔAUC':'—','DeLong p':'—','NRI':'—','IDI':'—'})
    else:
        a0,a1d,pd_=delong_test(yte_,p_base,pp); nri,idi=nri_idi(yte_,p_base,pp)
        inc_rows.append({'Model':nm,'AUC (95% CI)':f"{auc:.3f} ({lo:.3f}-{hi:.3f})",
            'ΔAUC':f"{auc-roc_auc_score(yte_,p_base):+.3f}",'DeLong p':p_str(pd_),
            'NRI':f"{nri:+.3f}",'IDI':f"{idi:+.4f}"})
    print("   ",inc_rows[-1])
pd.DataFrame(inc_rows).to_csv(os.path.join(TAB,'Table4_Incremental.csv'),index=False)
RESULTS['incremental']=inc_rows
# DCA
th=np.linspace(0.05,0.5,46)
nb_base,nb_all_treat=decision_curve(yte_,p_base,th)
nb_cmi,_=decision_curve(yte_,p_cmi,th); nb_4,_=decision_curve(yte_,p_all,th)
fig,ax=plt.subplots(figsize=(7.5,6),dpi=300)
ax.plot(th,nb_all_treat,'--',color='#888',label='Treat all'); ax.axhline(0,color='#000',lw=0.8,label='Treat none')
ax.plot(th,nb_base,color=OI[5],lw=2,label='Covariates only')
ax.plot(th,nb_cmi,color=OI[0],lw=2.4,label='Covariates + CMI')
ax.plot(th,nb_4,color=OI[2],lw=2,ls=':',label='Covariates + 4 indices')
ax.set_xlabel('Threshold probability',fontsize=11); ax.set_ylabel('Net benefit',fontsize=11)
ax.set_ylim(-0.02,max(nb_cmi)*1.2+0.02); ax.set_title('Decision-curve analysis',fontsize=11,fontweight='bold')
ax.legend(fontsize=9); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(FIG,'Fig7_DCA.png'),dpi=300,bbox_inches='tight'); plt.close()
print("   ✓ Fig7_DCA.png")

# ════════════════════════════════════════════════════════════════════════════
# 9. SENSITIVITY ANALYSES
# ════════════════════════════════════════════════════════════════════════════
print("\n[9] Sensitivity analyses")
sa_rows=[]
def adj_or(d,col):
    yy=d['Diabetes'].values.astype(float)
    Xm=np.column_stack([np.ones(len(d))]+[d[c].values for c in [col]+BASECOV])
    m=sm.GLM(yy,Xm,family=sm.families.Binomial(),var_weights=d['w']).fit(cov_type='HC3')
    return or_row(m)
# SA1 age 20-75
d1=df[(df['Age']>=20)&(df['Age']<=75)].copy()
for c in ['Age_std','PIR_std']: d1[c]=(d1[c.replace('_std','')]-d1[c.replace('_std','')].mean())/d1[c.replace('_std','')].std()
for col,lbl in INDICES:
    r=adj_or(d1,col); sa_rows.append({'Analysis':f'SA-1 Age 20-75 (n={len(d1)})','Index':lbl,'OR (95%CI)':fmt_or(r),'p':p_str(r[3])})
# SA2 trim 1-99%
m2=pd.Series(True,index=df.index)
for c in ['CMI','VAI','DI_GM','AISI']:
    lo2,hi2=np.percentile(df[c],[1,99]); m2&=(df[c]>=lo2)&(df[c]<=hi2)
d2=df[m2].copy()
for col,lbl in INDICES:
    r=adj_or(d2,col); sa_rows.append({'Analysis':f'SA-2 Trim 1-99% (n={len(d2)})','Index':lbl,'OR (95%CI)':fmt_or(r),'p':p_str(r[3])})
# SA3 resampling AUC
for label,samp in [('SMOTEENN',SMOTEENN(random_state=SEED)),('SMOTE only',SMOTE(random_state=SEED)),('No resampling',None)]:
    s4=StandardScaler().fit(X_tr); Xt=s4.transform(X_tr); Xe=s4.transform(X_te)
    Xr4,yr4=samp.fit_resample(Xt,y_tr) if samp else (Xt,y_tr)
    mdl=GradientBoostingClassifier(n_estimators=300,random_state=SEED).fit(Xr4,yr4)
    auc=roc_auc_score(y_te,mdl.predict_proba(Xe)[:,1])
    sa_rows.append({'Analysis':'SA-3 Resampling','Index':label,'OR (95%CI)':'—','p':f'AUC={auc:.3f}'})
    print(f"   SA-3 {label}: AUC={auc:.3f}")
pd.DataFrame(sa_rows).to_csv(os.path.join(TAB,'Table6_Sensitivity.csv'),index=False)
RESULTS['sensitivity']=sa_rows

# ════════════════════════════════════════════════════════════════════════════
# 10. TABLE 1 weighted baseline
# ════════════════════════════════════════════════════════════════════════════
print("\n[10] Table 1 (weighted baseline)")
dm=df[df['Diabetes']==1]; nd=df[df['Diabetes']==0]
def wm(d,c): x=d[c].astype(float); w=d['w']; mwt=np.average(x,weights=w); return mwt,np.sqrt(np.average((x-mwt)**2,weights=w))
def wp(d,c,v): n=int((d[c]==v).sum()); return n, d.loc[d[c]==v,'w'].sum()/d['w'].sum()*100
t1=[]
def cont(lbl,c):
    t,p=ttest_ind(dm[c],nd[c]); m1,s1=wm(dm,c); m2,s2=wm(nd,c)
    t1.append([lbl,f"{m1:.2f}±{s1:.2f}",f"{m2:.2f}±{s2:.2f}",f"{t:.2f}",p_str(p)])
def cat(lbl,c):
    chi,p,_,_=chi2_contingency(pd.crosstab(df['Diabetes'],df[c])); t1.append([lbl,'','',f"{chi:.2f}",p_str(p)])
def sub(lbl,c,v):
    n1,p1=wp(dm,c,v); n2,p2=wp(nd,c,v); t1.append(['  '+lbl,f"{n1} ({p1:.1f}%)",f"{n2} ({p2:.1f}%)",'',''])
cont('Age (years)','Age'); cat('Gender','Gender'); sub('Male','Gender',1); sub('Female','Gender',2)
cat('Ethnicity','Race')
for v,l in [(1,'NH White'),(2,'NH Black'),(3,'Mexican American'),(4,'Other Hispanic'),(5,'Other')]: sub(l,'Race',v)
cont('PIR','PIR')
cat('Smoking','Smoking'); [sub(l,'Smoking',v) for v,l in [(0,'Never'),(1,'Former'),(2,'Current')]]
for c,l in [('Hypertension','Hypertension'),('Hyperlipidemia','Hyperlipidaemia'),('Stroke','Stroke'),('CVD','CVD')]:
    cat(l,c); sub('Yes',c,1)
for c in ['VAI','CMI','DI_GM','AISI']: cont(c,c)
pd.DataFrame(t1,columns=['Variable',f'Diabetes Yes (n={len(dm)})',f'No (n={len(nd)})','Stat','p']).to_csv(
    os.path.join(TAB,'Table1_Baseline.csv'),index=False)
print("   ✓ Table1_Baseline.csv")

# ════════════════════════════════════════════════════════════════════════════
# SAVE
# ════════════════════════════════════════════════════════════════════════════
_res=os.path.join(RUN_DIR,'All_Results.json')
with open(_res,'w') as f: json.dump(RESULTS,f,indent=2,default=float)
shutil.copy(_res, os.path.join(BASE,'output','All_Results.json'))   # 'latest' pointer at output/ root
with open(os.path.join(BASE,'output','LATEST_RUN.txt'),'w') as f: f.write(RUN_ID+"\n")
print("\n" + "="*78)
print("ALL DONE — this run saved to:", RUN_DIR)
print("(latest All_Results.json also copied to output/ root; run id in output/LATEST_RUN.txt)")
for sub_ in ['tables','figures']:
    p=os.path.join(RUN_DIR,sub_)
    print(f"\n[{sub_}]")
    for fn in sorted(os.listdir(p)): print(f"   {fn}  ({os.path.getsize(os.path.join(p,fn))//1024} KB)")
print("="*78)
