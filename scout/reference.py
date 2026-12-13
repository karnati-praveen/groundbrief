"""Static reference data used by the agent.

Every hard-coded assumption lives in this one file so it is easy to review and
easy to defend in a code review: which countries Adzuna serves, which currency
each uses, approximate exchange rates, how to recognise pay periods, and how to
merge different spellings of the same skill.

Nothing here is *market data*. All market numbers in the brief are computed in
`analysis.py` from the postings that the Adzuna API returns.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Adzuna countries
# ---------------------------------------------------------------------------
# Adzuna has one endpoint per country: /v1/api/jobs/{country}/search/{page}.
# Salaries come back in that country's local currency.
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    # code: (country name, local currency)
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}


def local_currency(country: str) -> str:
    """Local currency for an Adzuna country code (USD if the code is unknown)."""
    return ADZUNA_COUNTRIES.get(country.lower(), ("", "USD"))[1]


# A small lookup used only as a FALLBACK when the LLM planner is unavailable.
# Normally the LLM maps "Bangalore" -> "in" itself.
KNOWN_LOCATIONS: dict[str, str] = {
    # India
    "india": "in", "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in",
    "new delhi": "in", "hyderabad": "in", "chennai": "in", "pune": "in", "kolkata": "in",
    "gurgaon": "in", "gurugram": "in", "noida": "in", "karnataka": "in", "maharashtra": "in",
    # United States
    "usa": "us", "us": "us", "united states": "us", "america": "us", "texas": "us",
    "california": "us", "new york": "us", "austin": "us", "houston": "us", "dallas": "us",
    "san antonio": "us", "san francisco": "us", "seattle": "us", "chicago": "us",
    "boston": "us", "florida": "us", "washington": "us",
    # United Kingdom
    "uk": "gb", "united kingdom": "gb", "england": "gb", "scotland": "gb", "wales": "gb",
    "london": "gb", "manchester": "gb", "birmingham": "gb", "edinburgh": "gb",
    # Others
    "germany": "de", "berlin": "de", "munich": "de", "france": "fr", "paris": "fr",
    "canada": "ca", "toronto": "ca", "vancouver": "ca", "australia": "au", "sydney": "au",
    "melbourne": "au", "singapore": "sg", "netherlands": "nl", "amsterdam": "nl",
    "spain": "es", "madrid": "es", "italy": "it", "milan": "it", "poland": "pl",
    "warsaw": "pl", "brazil": "br", "mexico": "mx", "new zealand": "nz", "auckland": "nz",
    "south africa": "za", "johannesburg": "za", "cape town": "za", "switzerland": "ch",
    "zurich": "ch", "austria": "at", "vienna": "at", "belgium": "be", "brussels": "be",
}

# Locations that cannot be mapped to a single Adzuna country -> ambiguous request.
UNMAPPABLE_LOCATIONS = {
    "anywhere", "worldwide", "global", "globally", "international", "europe", "asia",
    "emea", "apac", "latam", "north america", "south america", "africa", "middle east",
}

# Single-word titles that span several unrelated disciplines. "Engineer" could be
# software, civil, mechanical, electrical... so the search cannot be planned well.
GENERIC_ROLES = {
    "engineer", "developer", "manager", "analyst", "consultant", "designer",
    "specialist", "associate", "technician", "administrator", "officer", "executive",
    "assistant", "coordinator", "lead", "architect", "scientist", "operator", "agent",
    "representative", "intern", "director", "supervisor", "advisor", "programmer",
}

# ---------------------------------------------------------------------------
# Employers that post under more than one name
# ---------------------------------------------------------------------------
# Display name -> other names the same employer posts under. Legal suffixes
# ("Pvt Ltd", "Inc") and "Family of Companies" are already removed in
# analysis.company_key, so only genuinely different names need listing. Names
# must match exactly after that, so unrelated firms (e.g. "Johnson Controls")
# never merge. Seen in real Adzuna data: "J&J Family of Companies" next to
# "Johnson & Johnson" in the same Bangalore search.
EMPLOYER_ALIASES: dict[str, list[str]] = {
    "Johnson & Johnson": ["J&J", "JNJ"],
    "JPMorgan Chase": ["JPMorganChase", "JP Morgan Chase", "J.P. Morgan", "JPMorgan", "JP Morgan"],
}

# ---------------------------------------------------------------------------
# Currency and pay periods
# ---------------------------------------------------------------------------
# Approximate units of each currency per 1 USD. These are STATIC reference rates,
# used only when the user asks for a currency different from the postings' local
# currency. Every brief that relies on them says so in its run notes.
FX_RATES_AS_OF = "2026 (approximate, static)"
FX_PER_USD: dict[str, float] = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 85.0, "AUD": 1.52, "CAD": 1.37,
    "SGD": 1.34, "CHF": 0.88, "NZD": 1.68, "ZAR": 18.0, "BRL": 5.6, "MXN": 18.5,
    "PLN": 4.0,
}

# Multipliers that turn a pay amount for one period into an annual amount.
# 2080 hours = 40 h/week * 52 weeks; 260 working days = 5 days * 52 weeks.
PERIOD_TO_ANNUAL: dict[str, float] = {
    "hourly": 2080.0,
    "daily": 260.0,
    "weekly": 52.0,
    "monthly": 12.0,
    "annual": 1.0,
}

# Magnitude bands used to guess the pay period when the posting text has no
# explicit cue such as "per hour". Adzuna has no "period" field, so a US posting
# can say 25 (hourly) or 52,000 (annual) in the same field.
#   amount <= hourly_max             -> hourly
#   hourly_max < amount < annual_min -> monthly
#   amount >= annual_min             -> annual
# Values are in local currency. Daily/weekly pay is only detected from text cues.
PAY_BANDS: dict[str, tuple[float, float]] = {
    # currency: (hourly_max, annual_min)
    "USD": (200, 15_000),
    "GBP": (150, 10_000),
    "EUR": (150, 10_000),
    "INR": (2_000, 100_000),   # monthly INR pay is roughly 10k-99k; annual >= 1 lakh
    "AUD": (250, 20_000),
    "CAD": (250, 20_000),
    "NZD": (250, 20_000),
    "SGD": (250, 15_000),
    "CHF": (250, 30_000),
    "ZAR": (1_000, 60_000),
    "BRL": (300, 25_000),
    "MXN": (1_000, 100_000),
    "PLN": (300, 30_000),
}

# Annualised salaries outside [annual_min * LOW, annual_min * HIGH] are treated
# as data-entry errors and excluded (and counted in the run notes).
OUTLIER_LOW_FACTOR = 0.5
OUTLIER_HIGH_FACTOR = 100.0

# Explicit pay-period cues in posting text. To avoid false positives such as
# "40 hours a week" or "annual leave", a cue only counts when it follows a
# money amount ("$25/hr", "INR 6 LPA") or is an unambiguous pay phrase
# ("hourly rate", "per annum", "monthly salary").
_MONEY = r"(?:[$£€₹]|rs\.?|inr|usd|gbp|eur|aud|cad|sgd)\s*\d[\d,.]*\s*(?:k|l|lakh|lakhs)?\s*"
PERIOD_CUES: dict[str, re.Pattern[str]] = {
    "hourly": re.compile(_MONEY + r"(?:/|per|an|a)\s*(?:hour|hr|h)\b|\bhourly\s+(?:rate|pay|wage)\b", re.I),
    "daily": re.compile(_MONEY + r"(?:/|per|a)\s*day\b|\b(?:day|daily)\s+rate\b", re.I),
    "weekly": re.compile(_MONEY + r"(?:/|per|a)\s*(?:week|wk)\b|\bweekly\s+(?:pay|salary|rate)\b", re.I),
    "monthly": re.compile(_MONEY + r"(?:/|per|a)\s*(?:month|mo)\b|\bmonthly\s+(?:salary|pay|stipend|ctc)\b", re.I),
    "annual": re.compile(
        _MONEY + r"(?:/|per|a)\s*(?:annum|year|yr)\b|\bper\s+annum\b|\blpa\b"
        r"|\bannual\s+(?:salary|ctc|package|compensation)\b",
        re.I,
    ),
}

# ---------------------------------------------------------------------------
# Skills: canonical name -> spellings that mean the same skill
# ---------------------------------------------------------------------------
# Matching uses a key that drops case, spaces and punctuation (except + and #),
# so "Power-BI", "power bi" and "PowerBI" all become "powerbi". The alias lists
# only need to cover spellings that differ by more than that.
SKILL_ALIASES: dict[str, list[str]] = {
    # data and analytics
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres", "postgre sql", "psql"],
    "MySQL": ["mysql"],
    "SQL Server": ["sql server", "mssql", "ms sql", "microsoft sql server"],
    "T-SQL": ["t-sql", "transact-sql"],
    "Oracle": ["oracle", "oracle db", "oracle database"],
    "MongoDB": ["mongodb", "mongo"],
    "Python": ["python", "python3", "python 3"],
    "R": ["r", "r programming", "rstudio"],
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "VBA": ["vba", "excel vba"],
    "Power BI": ["power bi", "microsoft power bi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "Looker Studio": ["looker studio", "google data studio", "data studio"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch", "torch"],
    "Statistics": ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"],
    "Data Modeling": ["data modeling", "data modelling"],
    "Data Pipelines": ["data pipelines", "data pipeline"],
    "Data Visualization": ["data visualization", "data visualisation"],
    "ETL": ["etl", "etl pipelines"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Hadoop": ["hadoop"],
    "Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Redshift": ["redshift", "amazon redshift"],
    "Databricks": ["databricks"],
    "Google Analytics": ["google analytics", "ga4"],
    "A/B Testing": ["a/b testing", "ab testing", "a/b tests", "split testing"],
    # cloud and engineering platforms
    "AWS": ["aws", "amazon web services", "aws cloud", "aws services"],
    "Azure": ["azure", "microsoft azure", "azure cloud", "azure cloud services", "azure cloud technologies", "azure services"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Linux": ["linux"],
    "Git": ["git"],
    "CI/CD": ["ci/cd", "ci cd", "continuous integration"],
    # programming languages and frameworks
    "Java": ["java"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "Node.js": ["node.js", "nodejs", "node"],
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular", "angularjs", "angular.js"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    ".NET": [".net", "dotnet", "asp.net", ".net core"],
    "Go": ["go", "golang"],
    "Rust": ["rust"],
    "Ruby": ["ruby"],
    "PHP": ["php"],
    "Scala": ["scala"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "restful apis"],
    "Microservices": ["microservices", "microservice architecture"],
    "Agile": ["agile", "scrum", "agile/scrum"],
    "Jira": ["jira"],
    # mechanical / electrical / civil engineering
    "AutoCAD": ["autocad", "auto cad"],
    "SolidWorks": ["solidworks", "solid works"],
    "MATLAB": ["matlab"],
    "Simulink": ["simulink"],
    "ANSYS": ["ansys"],
    "Revit": ["revit"],
    "Civil 3D": ["civil 3d", "autocad civil 3d"],
    "CAD": ["cad"],
    "FEA": ["fea", "finite element analysis"],
    "GD&T": ["gd&t", "geometric dimensioning and tolerancing"],
    "PLC Programming": ["plc", "plcs", "plc programming"],
    "SCADA": ["scada"],
    "Six Sigma": ["six sigma", "lean six sigma"],
    # business systems
    "SAP": ["sap"],
    "Salesforce": ["salesforce", "sfdc"],
}

# Broad fields and buzzwords that name the job, a trend or an industry rather
# than a tool or method a candidate can list. The model sometimes extracts them
# ("AI", "Automation", "Application Development" and "Data Analytics" all came
# up in the live Bangalore run); they are not counted as skills. Matched on the
# spelling-insensitive key, so "Data-Analytics" is caught too. A term in
# SKILL_ALIASES is never treated as generic.
GENERIC_SKILL_TERMS = {
    "ai", "artificial intelligence", "automation", "intelligent automation",
    "analytics", "data analytics", "analysis", "data analysis",
    "development", "application development", "software development",
    "technology", "technologies", "it", "engineering", "programming", "coding",
    "cloud", "computer science",
}
# "Banking domain", "healthcare domain knowledge": industries, not skills.
DOMAIN_TERM_RE = re.compile(r"\bdomain(?:\s+(?:knowledge|expertise|experience))?$", re.I)

# Spellings that are also ordinary English words or single letters. The
# lexicon fallback (used only if the LLM extraction fails) skips them because a
# plain text scan cannot tell "Go" the language from "go" the verb, or "Excel"
# the tool from "excel at". LLM-extracted skills may still use them.
AMBIGUOUS_IN_PROSE = {
    "r", "go", "rest", "node", "spark", "excel", "swift", "ruby", "rust", "js", "ts",
    "ml", "sap", "cad", "torch", "mongo", "plc", "oracle", "snowflake",
}
