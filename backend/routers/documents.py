# routers/documents.py
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from services.ocr_service import extract_text_from_pdf, extract_text_from_image
from services.supabase_doc_rag_service import supabase_doc_rag
from services.gemini_doc import analyze_with_gemini_with_context
from typing import Any, Dict, List, Optional

router = APIRouter()

# ───────────────────────── Helpers ─────────────────────────
import re
from datetime import datetime

MONEY_RE = re.compile(r"([\d\s]+)\s*(MAD|DH|DHS|Dirhams?)", re.I)
def build_contract_global_analysis(resume: dict, details: dict, anomalies: list) -> dict:
    employer = resume.get("employer") or "Employeur non détecté"
    employee = resume.get("employee") or "Employé non détecté"
    job = resume.get("jobTitle") or "Poste non détecté"
    ctype = resume.get("contractType") or "Type non détecté"
    start = resume.get("startDate") or "Date non précisée"
    salaire = resume.get("salaryGross")
    trial = (details.get("trialPeriod") or {}).get("duration")
    conges = (details.get("leavePolicy") or {}).get("annualDays")
    avantages = ", ".join(details.get("benefits") or [])

    # Déterminer un statut
    status = "ok"
    title = "Contrat conforme"
    if not salaire or not ctype:
        status = "warning"
        title = "Points critiques à corriger"
    if any(a.get("impact") == "Élevé" for a in anomalies):
        status = "alert"
        title = "Anomalies importantes"

    # Texte résumé
    summary = (
        f"{employee} en qualité de {job} au sein de {employer} "
        f"est engagé sous {ctype} à compter du {start} "
        f"avec un salaire brut mensuel de {salaire or 'N/A'} MAD."
    )

    highlights = [
        f"Type: {ctype}",
        f"Début: {start}",
        f"Salaire brut: {salaire or 'N/A'} MAD",
    ]
    if trial:
        highlights.append(f"Période d'essai: {trial}")
    if conges:
        highlights.append(f"{conges} jours de congés")
    if avantages:
        highlights.append(f"Avantages: {avantages}")

    return {
        "status": status,
        "title": title,
        "summary": summary,
        "highlights": highlights,
    }


def _clean_money(s: str) -> float:
    if not s:
        return 0.0
    s = s.replace("\u00a0", " ").replace(",", ".")
    digits = re.sub(r"[^\d.]", "", s)
    try:
        return float(digits) if digits else 0.0
    except:
        return 0.0

def _find_money(text: str) -> float:
    m = MONEY_RE.search(text or "")
    return _clean_money(m.group(1)) if m else 0.0

def _find_date(text: str) -> str | None:
    # formats fréquents : 01/11/2024, 1/11/2024, 01-11-2024
    m = re.search(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b", text)
    if not m:
        return None
    raw = m.group(1).replace("-", "/")
    try:
        dt = datetime.strptime(raw, "%d/%m/%Y")
        return dt.strftime("%Y-%m-%d")
    except:
        return raw  # on renvoie brut si parsing échoue

def _get(h, key):
    """Supporte dict OU objet (getattr)."""
    if isinstance(h, dict):
        return h.get(key)
    return getattr(h, key, None)

def _num(x, default: float = 0.0) -> float:
    try:
        return float(x) if x is not None else float(default)
    except Exception:
        return float(default)

def _as_list(x):
    return x if isinstance(x, list) else []

def _norm_cot_line(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalise une ligne de cotisation (libellé, montant, taux optionnel).
    """
    lib = (raw.get("libelle") or raw.get("label") or raw.get("code") or "").strip()
    taux = raw.get("taux")
    try:
        # on accepte 0.044 ou "4.4%" ou 4.4 → on ramène à 0.044
        if isinstance(taux, str) and taux.endswith("%"):
            taux = float(taux[:-1]) / 100.0
        elif isinstance(taux, (int, float)) and taux > 1.0:
            taux = float(taux) / 100.0
        elif isinstance(taux, (int, float)):
            taux = float(taux)
        else:
            taux = None
    except Exception:
        taux = None

    return {
        "libelle": lib or "Cotisation",
        "montant": _num(raw.get("montant")),
        "taux": taux,
        "type": raw.get("type") or raw.get("part") or ""  # optionnel (salariale/patronale)
    }

# ── En-têtes possibles d'une clause ──────────────────────────────────────────
# Couvre: Article / Clause / Section / Disposition / Titre (casse libre)
# Numéro arabe (12) ou romain (XII) optionnel, séparateur : - ou – optionnel
HEADING_RE = re.compile(
    r"(?mi)^\s*(?:article|clause|section|disposition|titre)\s*"
    r"(?:(\d+|[ivxlcdm]+))?\s*[:\-–]\s*(.+?)\s*$"
)

# Quelques titres "non numérotés" fréquents (ex: "Clause de non-concurrence")
# Si présents en début de ligne, on les traitera aussi comme des clauses.
UNNUMBERED_HEADINGS = [
    r"clause\s+de\s+non[-\s]?concurrence",
    r"clause\s+de\s+confidentialit[eé]",
    r"clause\s+p[eé]nal(e)?",
    r"clause\s+de\s+mobilit[eé]",
    r"p[ée]riode\s+d['']?essai",
    r"r[ée]mun[ée]ration(\s+et\s+avantages?)?",
    r"lieu\s+de\s+travail",
    r"cong[ée]s?",
    r"frais\s+de\s+d[ée]placements?",
    r"rupture|r[ée]siliation|pr[ée]avis",
    r"droit\s+applicable|comp[ée]tence\s+territoriale",
]
UNNUMBERED_RE = re.compile(rf"(?mi)^\s*({'|'.join(UNNUMBERED_HEADINGS)})\b.*$")

# Normalisation des intitulés (pour uniformiser les colonnes côté UI)
CLAUSE_NORMALIZER = [
    (re.compile(r"\b(engagement|embauche|objet)\b", re.I),            "Engagement / Objet"),
    (re.compile(r"\b(fonction|missions?|attributions?)\b", re.I),     "Fonction"),
    (re.compile(r"p[ée]riode\s+d['']essai", re.I),                    "Période d'essai"),
    (re.compile(r"\b(r[ée]mun[ée]ration|salaire|avantages?)\b", re.I),"Rémunération et avantages"),
    (re.compile(r"\b(lieu\s+de\s+travail)\b", re.I),                  "Lieu de travail"),
    (re.compile(r"\b(d[ée]placements?|indemnit[ée]s?\s+de\s+transport)\b", re.I),
                                                                      "Frais de déplacements"),
    (re.compile(r"\b(cong[ée]s?)\b", re.I),                           "Congés"),
    (re.compile(r"\b(non[-\s]?concurrence)\b", re.I),                 "Non-concurrence"),
    (re.compile(r"\b(confidentialit[eé])\b", re.I),                   "Confidentialité"),
    (re.compile(r"\b(mobilit[eé])\b", re.I),                          "Mobilité"),
    (re.compile(r"\b(rupture|r[ée]siliation|pr[ée]avis)\b", re.I),    "Rupture"),
    (re.compile(r"\b(droit\s+applicable|comp[ée]tence)\b", re.I),     "Droit applicable"),
]

def _normalize_clause_title(raw_title: str) -> str:
    t = (raw_title or "").strip()
    for rx, label in CLAUSE_NORMALIZER:
        if rx.search(t):
            return label
    return t[:1].upper() + t[1:]

def _slice_blocks_by_headers(text: str, header_spans: list[tuple[int, int, str]]) -> list[dict]:
    """
    Prend une liste de (start, end_of_header_line, title) et découpe le texte
    en blocs [header .. next_header). Renvoie des dicts name/present/detail.
    """
    clauses = []
    for i, (start, header_end, title) in enumerate(header_spans):
        nxt = header_spans[i + 1][0] if i + 1 < len(header_spans) else len(text)
        block = text[header_end:nxt].strip()
        # Nettoyage
        block = re.sub(r"\n{2,}", "\n", block).strip()
        detail = block if len(block) <= 1600 else (block[:1550].rstrip() + " …")

        clauses.append({
            "name": _normalize_clause_title(title),
            "present": True,
            "detail": detail,
        })
    return clauses

def extract_clauses_from_contract(text: str) -> list[dict]:
    """
    Ultra-flex: détecte Article/Clause/Section/Disposition/Titre (+ num romain/arabe)
    et aussi des en-têtes usuels non numérotés. Retourne une liste structurée.
    """
    if not text:
        return []

    lines = text.splitlines()
    header_spans: list[tuple[int, int, str]] = []

    # 1) En-têtes "classiques" (Article/Clause/Section/…)
    for m in HEADING_RE.finditer(text):
        # position de fin de la ligne d'en-tête
        line_end = text.find("\n", m.end()) 
        if line_end == -1:
            line_end = m.end()
        title = m.group(2).strip()
        header_spans.append((m.start(), line_end, title))

    # 2) En-têtes "non numérotés" (ex: "Clause de non-concurrence" ou "Congés")
    if not header_spans:
        for m in UNNUMBERED_RE.finditer(text):
            line_end = text.find("\n", m.end())
            if line_end == -1:
                line_end = m.end()
            title = m.group(1)
            header_spans.append((m.start(), line_end, title))

    # Rien trouvé → pas de découpe par titres
    if not header_spans:
        return []

    # Ordonner et dédupliquer par position
    header_spans.sort(key=lambda x: x[0])

    # 3) Construire les blocs
    return _slice_blocks_by_headers(text, header_spans)

def extract_contract_fields(text: str) -> Dict[str, Any]:
    """
    Fallback minimal pour extraire des infos clés d'un contrat FR (CDI/CDD...) depuis du texte OCR.
    Vise à remplir la modale quand le LLM ne renvoie rien.
    """
    t = (text or "").replace("\u00a0", " ")
    low = t.lower()

    # Type de contrat
    contract_type = None
    if re.search(r"\b(cdi)\b", low):
        contract_type = "CDI"
    elif re.search(r"\b(cdd)\b", low):
        contract_type = "CDD"
    elif re.search(r"\b(stage|stagiaire)\b", low):
        contract_type = "Stage"

    # Employeur (lignes "La Société X", "Société X", "Entreprise X")
    employer = None
    m = re.search(r"(?:la\s+Soci[eé]t[eé]\s+|Soci[eé]t[eé]\s+|Entreprise\s+)([A-Z0-9][^\n,;]+)", t)
    if m:
        employer = m.group(1).strip()

    # Employé (après "ET" … ou "Monsieur/Madame …")
    employee = None
    m = re.search(r"\b(Monsieur|Madame)\s+([A-Z][^\n,]+)", t)
    if m:
        employee = m.group(2).strip()

    # Poste / fonction
    job_title = None
    m = re.search(r"fonction\s+d['']?([A-Za-zÀ-ÿ \-/]+)", low)
    if m:
        job_title = m.group(1).strip().title()
    else:
        m2 = re.search(r"exercer la fonction d['']?([A-Za-zÀ-ÿ \-/]+)\.", t, re.I)
        if m2:
            job_title = m2.group(1).strip()

    # Dates
    start_date = None
    # "à compter du 01/11/2024" ou "à compter du 1/11/2024"
    m = re.search(r"\b(compter|d[eé]but)\s+du\s+(\d{1,2}[/-]\d{1,2}[/-]\d{4})", low)
    if m:
        start_date = _find_date(m.group(2))
    if not start_date:
        start_date = _find_date(t)

    # Salaire brut (mensuel) – cherche "Salaire mensuel brut : 8 500 MAD"
    salary_gross = None
    m = re.search(r"Salaire\s+(?:mensuel\s+)?brut\s*:\s*([^\n]+)", t, re.I)
    if m:
        salary_gross = _find_money(m.group(1))

    # Salaire net (si mentionné)
    salary_net = None
    m = re.search(r"Salaire\s+(?:mensuel\s+)?net\s*:\s*([^\n]+)", t, re.I)
    if m:
        salary_net = _find_money(m.group(1))

    # Période d'essai
    trial_present = False
    trial_duration = None
    if re.search(r"p[eé]riode d['']essai", low):
        trial_present = True
        m = re.search(r"[Pp]ériode d['']essai\s*:\s*([^\n]+)", t)
        if m:
            trial_duration = m.group(1).strip()
        else:
            # "Période d'essai : 1 mois"
            m2 = re.search(r"essai\s*:\s*(\d+\s*(?:mois|jours?))", low)
            if m2:
                trial_duration = m2.group(1)

    # Congés annuels
    leave_days = None
    m = re.search(r"(\d+)\s+jours?\s+ouvrables?/an", low)
    if m:
        leave_days = int(m.group(1))

    # Indemnité transport / avantages
    allowances = 0.0
    m = re.search(r"Indemnit[eé].*?:\s*([^\n]+)", t, re.I)
    if m:
        allowances = _find_money(m.group(1))

    benefits = []
    if re.search(r"\bCIMR\b", t):
        benefits.append("Affiliation CIMR")
    if re.search(r"assurance\s+maladie", low):
        benefits.append("Assurance maladie")
    if allowances > 0:
        benefits.append(f"Indemnité de transport: {int(allowances)} MAD")

    # Anomalies minimales
    anomalies = []
    if contract_type is None:
        anomalies.append({
            "type": "warning",
            "title": "Type de contrat non détecté",
            "description": "Impossible d'identifier CDI/CDD/Stage dans le document.",
            "impact": "Moyen"
        })
    if salary_gross is None:
        anomalies.append({
            "type": "warning",
            "title": "Salaire brut non détecté",
            "description": "Le salaire brut mensuel n'apparaît pas clairement.",
            "impact": "Moyen"
        })

    recommandations = []
    if trial_present and trial_duration:
        recommandations.append(f"Vérifiez que la période d'essai ({trial_duration}) respecte la convention applicable.")
    if leave_days:
        recommandations.append(f"Les congés annuels indiqués: {leave_days} jours. Comparez avec le minimum légal.")

    return {
        "resume": {
            "employer": employer,
            "employee": employee,
            "jobTitle": job_title,
            "contractType": contract_type,
            "startDate": start_date,
            "endDate": None,
            "salaryGross": salary_gross,
            "salaryNet": salary_net,
        },
        "details": {
            "workingTime": None,
            "trialPeriod": {"present": trial_present, "duration": trial_duration} if trial_present else {"present": False},
            "leavePolicy": {"annualDays": leave_days} if leave_days else None,
            "salaryBreakdown": {"base": salary_gross, "allowances": allowances or None},
            "benefits": benefits,
            "clauses": [],
            "termination": None,
            "governingLaw": None,
        },
        "anomalies": anomalies,
        "recommandations": recommandations,
    }

def build_global_analysis(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Construit une synthèse dynamique pour l'UI à partir de l'analyse LLM.
    Renvoie:
      {
        "status": "ok|warning|alert",
        "title": "Bulletin conforme|Bulletin à vérifier|Anomalies détectées",
        "deductionRate": 22.0,
        "highlights": ["...", "..."],
        "summary": "texte court"
      }
    """
    r = analysis.get("resume", {}) or {}
    d = analysis.get("details", {}) or {}
    anomalies = analysis.get("anomalies", []) or []

    brut = _num(r.get("salaireBrut")) or _num(d.get("salaireBase"))
    net = _num(r.get("salaireNet")) or _num(d.get("netAPayer"))
    cot_resume = _num(r.get("cotisations"))
    imp_resume  = _num(r.get("impots"))

    cot_details = sum(_num(x.get("montant")) for x in _as_list(d.get("cotisations")) if isinstance(x, dict))
    imp_details = sum(_num(x.get("montant")) for x in _as_list(d.get("impots")) if isinstance(x, dict))

    cot = cot_resume if cot_resume > 0 else cot_details
    imp = imp_resume if imp_resume > 0 else imp_details

    # Taux de prélèvement robuste
    deduction_rate = 0.0
    if brut > 0:
        if net > 0:
            deduction_rate = max(0.0, round(((brut - net) / brut) * 100.0, 1))
        else:
            deduction_rate = max(0.0, round(((cot + imp) / brut) * 100.0, 1))

    # Cohérence net
    expected_net = brut - (cot + imp)
    net_ecart_abs = abs(expected_net - net) if brut > 0 and net > 0 else 0.0
    net_ecart_tol = max(0.02 * brut, 50.0)  # 2% du brut ou 50 MAD

    flags: List[str] = []
    status = "ok"

    # Seuils usuels Maroc : ~10–45%
    if deduction_rate < 10 or deduction_rate > 45:
        flags.append("Taux de prélèvement inhabituel.")
        status = "warning"

    if net > 0 and net_ecart_abs > net_ecart_tol:
        flags.append("Écart entre le net calculé et le net déclaré.")
        status = "warning"

    if any((a.get("impact", "").lower() == "élevé") for a in anomalies if isinstance(a, dict)):
        status = "alert"

    title = {
        "ok": "Bulletin conforme",
        "warning": "Bulletin à vérifier",
        "alert": "Anomalies détectées"
    }.get(status, "Analyse")

    highlights: List[str] = []
    if brut > 0:
        highlights.append(f"Salaire brut: {int(brut)} MAD")
    if net > 0:
        highlights.append(f"Salaire net: {int(net)} MAD")
    highlights.append(f"Taux de prélèvement: {deduction_rate:.1f}%")
    if flags:
        highlights.extend(flags)

    # Si le LLM a déjà fourni une synthèse (meta.summary), on la privilégie
    meta_summary = (analysis.get("meta") or {}).get("summary")
    if isinstance(meta_summary, str) and meta_summary.strip():
        summary = meta_summary.strip()
    else:
        summary = (
            f"Votre bulletin présente un taux de prélèvement de {deduction_rate:.1f}%. "
            "Les résultats semblent conformes." if status == "ok" else
            f"Taux de prélèvement {deduction_rate:.1f}%. "
            "Certaines vérifications sont recommandées." if status == "warning" else
            f"Taux de prélèvement {deduction_rate:.1f}%. "
            "Des anomalies importantes ont été détectées."
        )

    return {
        "status": status,
        "title": title,
        "deductionRate": deduction_rate,
        "highlights": highlights,
        "summary": summary
    }

# ───────────────────────── Endpoint ─────────────────────────

@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    doc_type: Optional[str] = Form(None),  # "contract" pour les contrats, sinon bulletin par défaut
):
    file_bytes = await file.read()
    try:
        # 1) OCR selon le type MIME
        if file.content_type == "application/pdf":
            text = extract_text_from_pdf(file_bytes)
        elif file.content_type in {"image/jpeg", "image/jpg", "image/png"}:
            text = extract_text_from_image(file_bytes)
        else:
            raise HTTPException(
                status_code=415,
                detail=f"Format non pris en charge: {file.content_type}",
            )

        # 2) Stockage + indexation RAG (best-effort)
        try:
            doc_id = supabase_doc_rag.store_user_document(
                title=file.filename or "Document utilisateur",
                text=text,
                user_id=1,  # TODO: remplacer par l'ID utilisateur réel
                mime_type=file.content_type,
                source="user_upload"
            )
            supabase_doc_rag.chunk_and_store_documents(doc_id=doc_id)
            supabase_doc_rag.embed_new_chunks()
            supabase_doc_rag.build_or_load_faiss()
        except Exception as e:
            print(f"⚠️ Erreur stockage/indexation: {e}")

        # 3) RAG: recherche de contexte
        hits = supabase_doc_rag.search(text, top_k=6)
        contexts = [_get(h, "text") for h in hits if _get(h, "text")]

        # 4) Analyse LLM enrichie par le contexte
        analysis = analyze_with_gemini_with_context(text, contexts)
        if isinstance(analysis, dict) and "error" in analysis:
            raise HTTPException(status_code=500, detail="Erreur d'analyse Gemini")
        if not isinstance(analysis, dict):
            analysis = {}

        # 5) Enrichissements "payslip" (bulletin)
        r_src = analysis.get("resume", {}) or {}
        d_src = analysis.get("details", {}) or {}

        # normalise les cotisations et ajoute taux si absent (valeurs par défaut indicative)
        cot_src = [_norm_cot_line(x) for x in _as_list(d_src.get("cotisations"))]
        # valeurs par défaut si rien trouvé
        if not cot_src:
            cot_src = [
                {"libelle": "CNSS", "montant": 0.0, "taux": 0.044, "type": "salariale"},
                {"libelle": "AMO", "montant": 0.0, "taux": 0.026, "type": "salariale"},
                {"libelle": "Retraite complémentaire (CIMR)", "montant": 0.0, "taux": 0.045, "type": "salariale"},
            ]

        # congés, ancienneté, taux IR (si pas fournis)
        conges = d_src.get("conges") or {"acquis": 0.0, "pris": 0.0, "solde": 0.0}
        anciennete = d_src.get("anciennete") or {"annees": 0, "mois": 0}
        # taux IR effectif = IR / base imposable (ou sur brut si non fourni)
        impots_total = sum(_num(x.get("montant")) for x in _as_list(d_src.get("impots")))
        base_taxable = _num(d_src.get("baseTaxable"), 0.0)
        brut_for_rate = _num(r_src.get("salaireBrut")) or _num(d_src.get("salaireBase"))
        if base_taxable <= 0:
            base_taxable = brut_for_rate
        impot_rate = (impots_total / base_taxable) if base_taxable > 0 else 0.0

        # anomalies auto minimales (en plus des anomalies LLM)
        anomalies_ai = _as_list(analysis.get("anomalies"))
        anomalies_auto: List[Dict[str, Any]] = []

        # incohérence Net calculé
        brut = _num(r_src.get("salaireBrut")) or _num(d_src.get("salaireBase"))
        net = _num(r_src.get("salaireNet")) or _num(d_src.get("netAPayer"))
        cot_total = sum(_num(x.get("montant")) for x in cot_src)
        expected_net = brut - (cot_total + impots_total)
        if brut > 0 and net > 0 and round(net, 2) != round(expected_net, 2):
            anomalies_auto.append({
                "type": "warning",
                "title": "Écart Net à payer",
                "description": "Net != Brut - Cotisations - Impôts",
                "impact": "Moyen"
            })

        # CNSS / AMO manquantes
        cot_labels = { (x.get("libelle") or "").lower() for x in cot_src }
        if "cnss" not in cot_labels:
            anomalies_auto.append({
                "type": "warning",
                "title": "CNSS manquante",
                "description": "Aucune ligne CNSS détectée dans les cotisations.",
                "impact": "Élevé"
            })
        if "amo" not in cot_labels and "assurance maladie obligatoire" not in cot_labels:
            anomalies_auto.append({
                "type": "warning",
                "title": "AMO manquante",
                "description": "Aucune ligne AMO détectée dans les cotisations.",
                "impact": "Élevé"
            })

        # 6) Mapping UI bulletin
        analysis_ui = {
            "resume": {
                "salaireBrut": _num(r_src.get("salaireBrut")),
                "salaireNet": _num(r_src.get("salaireNet")),
                "cotisations": _num(r_src.get("cotisations")),
                "impots": _num(r_src.get("impots")),
            },
            "details": {
                "salaireBase": _num(d_src.get("salaireBase")),
                "primes": _as_list(d_src.get("primes")),
                "heuresSupp": _as_list(d_src.get("heuresSupp")),
                "cotisations": cot_src,
                "impots": _as_list(d_src.get("impots")),
                "netAPayer": _num(d_src.get("netAPayer")),
                "conges": conges,
                "anciennete": anciennete,
                "impotRate": round(impot_rate, 4),
            },
            "anomalies": anomalies_ai + anomalies_auto,
            "recommandations": _as_list(analysis.get("recommandations")),
        }

        # 7) Synthèse globale bulletin
        analysis_global = build_global_analysis({
            "resume": analysis_ui["resume"],
            "details": analysis_ui["details"],
            "anomalies": analysis_ui["anomalies"],
            "meta": analysis.get("meta", {})
        })
        
        # 8) Détection/forçage mode contrat
        is_contract_req = (doc_type or "").lower() == "contract"
        looks_like_contract = bool(re.search(r"\bcontrat\b|\bCDI\b|\bCDD\b|p[eé]riode d['']essai", (text or ""), re.I))

        # Variables par défaut pour les contrats
        analysis_contract = None
        analysis_contract_global = None

        # Si c'est un contrat (explicite ou détecté)
        if is_contract_req or looks_like_contract:
            # On part d'abord de ce que renvoie le LLM
            meta_src = analysis.get("meta") or {}
            resume_contract = analysis.get("resume") or {}
            details_contract = analysis.get("details") or {}
            anomalies_llm = _as_list(analysis.get("anomalies"))
            reco_llm = _as_list(analysis.get("recommandations"))

            # Si les données LLM sont vides, on applique le fallback regex
            empty_llm = not any([
                resume_contract.get("employer"),
                resume_contract.get("jobTitle"),
                resume_contract.get("contractType"),
                details_contract.get("trialPeriod"),
                details_contract.get("leavePolicy"),
            ])
            
            if empty_llm:
                parsed = extract_contract_fields(text)
                # fusion douce : on ne remplace que les champs manquants
                resume_contract = {**parsed["resume"], **resume_contract}
                details_contract = {**parsed["details"], **details_contract}
                anomalies_llm = anomalies_llm + parsed.get("anomalies", [])
                reco_llm = reco_llm + parsed.get("recommandations", [])
            
            # Clauses : extraction si vide
            if not details_contract.get("clauses"):
                details_contract["clauses"] = extract_clauses_from_contract(text)

            # Clauses : normalisation pour le front (label/present/detail)
            clauses_in = details_contract.get("clauses") or []
            clauses_std = []
            for c in clauses_in:
                if isinstance(c, str):
                    title = (c.split("\n", 1)[0].strip()[:80] or "Clause")
                    clauses_std.append({"label": title, "present": True, "detail": c.strip()})
                elif isinstance(c, dict):
                    title = c.get("label") or c.get("name") or c.get("title") or c.get("clause") or "Clause"
                    detail = (c.get("detail") or c.get("text") or c.get("content") or "").strip()
                    present = bool(c.get("present", True))
                    clauses_std.append({"label": title, "present": present, "detail": detail})
            details_contract["clauses"] = clauses_std

            # Mapping contrat
            analysis_contract = {
                "meta": {
                    "docType": "contract",
                    "contractTitle": meta_src.get("title"),
                    "extractedFrom": file.filename,
                },
                "resume": {
                    "employer": resume_contract.get("employer"),
                    "employee": resume_contract.get("employee"),
                    "jobTitle": resume_contract.get("jobTitle"),
                    "contractType": resume_contract.get("contractType"),
                    "startDate": resume_contract.get("startDate"),
                    "endDate": resume_contract.get("endDate"),
                    "salaryGross": resume_contract.get("salaryGross"),
                    "salaryNet": resume_contract.get("salaryNet"),
                },
                "details": {
                    "workingTime": details_contract.get("workingTime"),
                    "trialPeriod": details_contract.get("trialPeriod"),
                    "leavePolicy": details_contract.get("leavePolicy"),
                    "salaryBreakdown": details_contract.get("salaryBreakdown"),
                    "benefits": details_contract.get("benefits", []),
                    "clauses": details_contract.get("clauses", []),
                    "termination": details_contract.get("termination"),
                    "governingLaw": details_contract.get("governingLaw"),
                },
                "anomalies": anomalies_llm,
                "recommandations": reco_llm,
            }

            # Résumé global du contrat
            analysis_contract_global = build_contract_global_analysis(
                analysis_contract["resume"],
                analysis_contract["details"],
                analysis_contract["anomalies"]
            )

        # 9) Réponse complète (TOUJOURS retournée)
        return {
            "fileName": file.filename,
            "mime": file.content_type,
            "contexts": contexts,
            "context_used": [
                {
                    "title": _get(h, "title"),
                    "source": _get(h, "source"),
                    "url": _get(h, "url"),
                    "ord": _get(h, "ord"),
                    "score": _get(h, "score"),
                }
                for h in hits
            ],
            "analysis": analysis_ui,                     # bulletin (toujours présent)
            "analysis_global": analysis_global,          # bulletin (header vert/violet)
            "analysis_contract": analysis_contract,      # contrat (None si pas un contrat)
            "analysis_contract_global": analysis_contract_global,  # résumé global contrat (None si pas un contrat)
            "analysis_raw": analysis,                    # debug
        }

    finally:
        await file.close()