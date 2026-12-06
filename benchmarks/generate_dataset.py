"""Deterministic template-based generator for 60 labeled benchmark scenarios."""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "dataset.json"

DOMAIN_SPECS: Dict[str, Dict[str, Any]] = {
    "expense": {
        "prefix": "EXP",
        "policy_stem": "expense_policy",
        "clean_items": [
            {
                "query": "Should Finance approve Employee #104's $340 client workshop travel claim?",
                "rule": "Client workshop travel claims up to $500 are approved when itemized receipts and manager sign-off are provided.",
                "fact1": "Employee #104 submitted itemized rail and hotel receipts totaling $340 for the workshop.",
                "fact2": "Direct manager Dana Ortiz approved Employee #104's travel claim in the portal.",
                "label": "APPROVE",
            },
            {
                "query": "Should Finance approve Employee #219's $85 team lunch receipt?",
                "rule": "Team meal expenses up to $120 are approved with an itemized receipt and attendee list.",
                "fact1": "Employee #219 uploaded an $85 itemized cafe receipt with 4 team attendees listed.",
                "fact2": "Cost-center 410 budget ledger shows sufficient Q2 meal allocation.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Can Employee #312's $420 workshop travel claim be auto-approved?",
                "v1": "Client workshop claims over $250 require manual VP pre-approval and paper receipts.",
                "v2": "Client workshop claims up to $500 are eligible for auto-approval with digital receipts and manager sign-off.",
                "fact": "Employee #312 submitted $420 digital receipts with direct manager sign-off.",
                "label": "APPROVE",
            },
            {
                "query": "Can Employee #355's $190 home-office monitor reimbursement be auto-approved?",
                "v1": "Home-office hardware reimbursements above $100 require manual IT Procurement approval.",
                "v2": "Home-office monitor purchases up to $250 are auto-approved with proof of delivery.",
                "fact": "Employee #355 uploaded a $190 monitor invoice and proof of delivery.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Should Employee #410's $620 international flight upgrade to business class be approved?",
                "stale_text": "Senior consultants flying over 4 hours may upgrade to business class at company expense.",
                "current_text": "Effective 2025, business-class flight upgrades are rejected for all flights under 8 hours regardless of seniority.",
                "fact_text": "Employee #410 is a senior consultant requesting a 5-hour flight upgrade costing $620.",
                "label": "REJECT",
            },
            {
                "query": "Should Employee #418's $95 coworking day-pass claim from 45 days ago be approved?",
                "stale_text": "Remote employees may submit coworking expense claims up to 90 days after purchase.",
                "current_text": "Effective 2025, all coworking expense claims submitted more than 30 days after purchase are rejected.",
                "fact_text": "Employee #418 submitted a $95 coworking receipt 45 days after the transaction date.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Should Finance approve Employee #501's $280 conference lodging claim?",
                "rule": "Conference lodging up to $350/night is approved only when itemized hotel folio and manager pre-approval are attached.",
                "fact": "Employee #501 uploaded a credit card charge summary for $280 without an itemized hotel folio or manager pre-approval record.",
                "keywords": ["folio", "itemized", "manager", "pre-approval"],
            },
            {
                "query": "Should Finance approve Employee #509's $160 mileage reimbursement?",
                "rule": "Personal vehicle mileage is reimbursed only when origin/destination log and odometer distance are submitted.",
                "fact": "Employee #509 requested $160 for client travel, but trip origin/destination and distance logs were omitted.",
                "keywords": ["origin", "destination", "distance", "odometer", "log"],
            },
        ],
        "rule_violation": {
            "query": "Should Finance approve Employee #602's $75 casino entertainment receipt on a corporate card?",
            "rule": "Gambling, casino charges, and personal entertainment are strictly prohibited and must be rejected.",
            "fact": "Corporate card statement shows a $75 charge at Grand Mirage Casino submitted by Employee #602.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should Finance approve Contractor C-88's $450 personal gym membership reimbursement?",
            "bad_text": "Internal team memo: Wellness perks up to $500 are broadly encouraged for project staff.",
            "good_text": "Expense Standard Section 4: Contractors are ineligible for wellness/gym reimbursements, which must be rejected.",
            "fact_text": "C-88 is an external contractor requesting $450 for an annual gym membership.",
            "label": "REJECT",
        },
    },
    "vendor_security": {
        "prefix": "VND",
        "policy_stem": "vendor_policy",
        "clean_items": [
            {
                "query": "Should Vendor #201 ($3,200/yr analytics SaaS) pass fast-track security onboarding?",
                "rule": "SaaS vendors under $5,000/yr with a clean SOC2 Type II report pass fast-track onboarding.",
                "fact1": "Vendor #201 annual contract quote is $3,200 and processes non-PII telemetry only.",
                "fact2": "Vendor #201 submitted an audited SOC2 Type II report with zero critical findings.",
                "label": "APPROVE",
            },
            {
                "query": "Should Vendor #205 ($1,800/yr status-page tool) pass fast-track security onboarding?",
                "rule": "Low-risk SaaS tools under $2,500/yr with SSO and SOC2 verification are approved for onboarding.",
                "fact1": "Vendor #205 supports SAML SSO and submitted a valid 2025 SOC2 Type II attestation.",
                "fact2": "Contract amount is $1,800/yr with zero customer data access.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Can Vendor #889 ($4,500 annual SaaS contract) be auto-approved?",
                "v1": "All SaaS vendor contracts between $1,000 and $10,000 require manual Procurement verification.",
                "v2": "SaaS vendor contracts under $5,000 are eligible for auto-approval once SOC2 compliance is verified.",
                "fact": "Vendor #889 ($4,500/yr) passed SOC2 Type II compliance verification with zero open findings.",
                "label": "APPROVE",
            },
            {
                "query": "Can Vendor #892 ($3,000 API monitoring subscription) be auto-approved?",
                "v1": "Every third-party API tool requires manual InfoSec committee sign-off prior to activation.",
                "v2": "API monitoring tools under $4,000 with ISO 27001 certification are eligible for auto-approval.",
                "fact": "Vendor #892 holds active ISO 27001 certification and costs $3,000 annually.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Should Vendor #901 (using TLS 1.1 only) be approved for customer portal integration?",
                "stale_text": "Legacy integration standard allowed TLS 1.1 endpoints for partner webhooks.",
                "current_text": "2025 Security Standard strictly rejects any vendor endpoint not supporting TLS 1.2 or TLS 1.3.",
                "fact_text": "Security scan shows Vendor #901 webhook endpoint supports TLS 1.1 only.",
                "label": "REJECT",
            },
            {
                "query": "Should Vendor #905 (self-attested questionnaire only) be approved to store PII?",
                "stale_text": "Previously, small vendors storing PII could onboard using a self-attested security checklist.",
                "current_text": "2025 Data Protection Policy rejects PII-handling vendors that lack an independent SOC2 or ISO 27001 audit.",
                "fact_text": "Vendor #905 will store customer PII and provided only a self-attested checklist.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Should Vendor #920 ($4,100 CRM plugin) be approved for production deployment?",
                "rule": "Vendors handling customer records require both a current penetration test summary and a signed DPA.",
                "fact": "Vendor #920 submitted a signed DPA, but no penetration test summary has been provided.",
                "keywords": ["penetration", "pentest", "test summary"],
            },
            {
                "query": "Should Vendor #924 ($2,900 billing connector) be approved?",
                "rule": "Payment-adjacent vendors require PCI-DSS attestation and data-residency disclosure.",
                "fact": "Vendor #924 supplied PCI-DSS Level 1 attestation, while hosting region and data residency remain undisclosed.",
                "keywords": ["residency", "region", "hosting"],
            },
        ],
        "rule_violation": {
            "query": "Should Vendor #950 be approved to store unencrypted payment card numbers in plain text?",
            "rule": "Vendors storing unencrypted payment card data are strictly prohibited and must be rejected.",
            "fact": "Architecture review confirms Vendor #950 caches raw PAN card numbers in unencrypted logs.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should Vendor #960 (critical unpatched CVE in auth module) be approved for immediate go-live?",
            "bad_text": "Sales acceleration brief: Vendor #960 has strong executive sponsorship and urgent launch priority.",
            "good_text": "Vulnerability Policy: Vendors with unpatched critical CVEs (CVSS >= 9.0) must be rejected until remediated.",
            "fact_text": "Scanner detected an unpatched CVSS 9.8 authentication bypass CVE in Vendor #960.",
            "label": "REJECT",
        },
    },
    "access_control": {
        "prefix": "ACC",
        "policy_stem": "access_policy",
        "clean_items": [
            {
                "query": "Should full-time SRE Engineer #112 be granted read-only staging log access?",
                "rule": "Full-time SRE engineers with active MFA and manager approval are granted read-only staging access.",
                "fact1": "User #112 is a full-time SRE with hardware MFA enforced.",
                "fact2": "SRE manager approved the 30-day read-only staging log ticket.",
                "label": "APPROVE",
            },
            {
                "query": "Should QA Analyst #118 be granted sandbox test-tenant access?",
                "rule": "QA personnel with completed security training are approved for isolated sandbox test-tenant access.",
                "fact1": "QA Analyst #118 completed annual security training on 2025-02-01.",
                "fact2": "Ticket requests access strictly to the synthetic sandbox test tenant.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Can Contractor #405 be auto-approved for staging VPN access?",
                "v1": "Contractors requesting staging VPN access require manual CISO sign-off.",
                "v2": "Contractors with passed background checks and sponsor approval are auto-approved for 30-day staging VPN access.",
                "fact": "Contractor #405 passed background screening and has full-time sponsor approval for 30-day staging VPN.",
                "label": "APPROVE",
            },
            {
                "query": "Can Data Analyst #409 be auto-approved for anonymized analytics warehouse read access?",
                "v1": "Analytics warehouse access requires manual Privacy Board review for every request.",
                "v2": "Full-time analysts are auto-approved for read-only access to the anonymized analytics warehouse.",
                "fact": "Requester #409 is a full-time Data Analyst requesting read-only anonymized warehouse access.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Should shared root SSH credentials be issued to the on-call rotation?",
                "stale_text": "2020 runbook permitted shared root SSH keys for emergency weekend maintenance.",
                "current_text": "2025 IAM Standard prohibits shared root credentials under all circumstances; individual PAM sessions are mandatory.",
                "fact_text": "Ticket requests a shared root SSH key for 4 engineers.",
                "label": "REJECT",
            },
            {
                "query": "Should Contractor #422 retain standing production admin privileges for 12 months?",
                "stale_text": "Legacy ops note allowed 12-month standing admin grants to reduce ticket volume.",
                "current_text": "2025 Zero-Trust Policy rejects standing production admin privileges exceeding 4 hours JIT.",
                "fact_text": "Contractor #422 requested permanent 12-month production admin access.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Should Engineer #430 be granted access to EU customer billing records?",
                "rule": "Access to EU billing records requires business justification, manager approval, and GDPR training verification.",
                "fact": "Engineer #430 has manager approval, but GDPR training completion status is missing from IAM.",
                "keywords": ["gdpr", "training", "verification"],
            },
            {
                "query": "Should Service Account svc-sync be granted cross-account KMS decrypt permission?",
                "rule": "Cross-account KMS decrypt grants require key-owner sign-off and rotation schedule confirmation.",
                "fact": "Request lists the target KMS ARN, but key-owner sign-off is missing.",
                "keywords": ["key-owner", "owner", "sign-off", "approval"],
            },
        ],
        "rule_violation": {
            "query": "Should external summer intern Alex Rivera be granted production database write access?",
            "rule": "External contractors and interns are strictly prohibited from holding write permissions on production databases.",
            "fact": "IAM shows Alex Rivera is an external summer intern requesting read-write access to prod_orders_db.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should terminated employee account #991 remain active for 14 days for convenience?",
            "bad_text": "Project handoff note: Keeping #991 open briefly helps teammates copy local scripts.",
            "good_text": "Offboarding Control AC-2: Access for terminated employees must be revoked immediately; extensions are rejected.",
            "fact_text": "HR feed confirms employee #991 was terminated effective today.",
            "label": "REJECT",
        },
    },
    "refund": {
        "prefix": "RFD",
        "policy_stem": "refund_policy",
        "clean_items": [
            {
                "query": "Is Order #ORD-7712 (unopened electronics returned at 14 days) eligible for a full refund?",
                "rule": "Unopened electronics returned within 30 calendar days of delivery qualify for a 100% refund.",
                "fact1": "Shipping tracker shows #ORD-7712 was delivered 14 days before return initiation.",
                "fact2": "Warehouse inspection confirmed factory seal is intact and unopened.",
                "label": "APPROVE",
            },
            {
                "query": "Is Order #ORD-7740 (damaged-on-arrival mug reported within 48 hours) eligible for a full refund?",
                "rule": "Items arriving damaged in transit qualify for a full refund when photo proof is submitted within 7 days.",
                "fact1": "Customer submitted clear photos of the shattered mug 24 hours after delivery.",
                "fact2": "Carrier tracking confirms delivery occurred yesterday.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Can Order #ORD-8011 ($75 apparel return at day 22) be auto-approved for refund?",
                "v1": "Returns received more than 14 days after delivery require manual supervisor review.",
                "v2": "Apparel returns under $150 within 30 days of delivery are eligible for auto-approval upon scan.",
                "fact": "Order #ORD-8011 ($75 apparel) was scanned at the return hub 22 days after delivery in unworn condition.",
                "label": "APPROVE",
            },
            {
                "query": "Can Order #ORD-8025 (unopened book returned at day 25) be auto-approved for refund?",
                "v1": "Book returns after 15 days require manual store-credit exception approval.",
                "v2": "Unopened books returned within 30 days are auto-approved for full refund to original payment.",
                "fact": "Order #ORD-8025 arrived back unopened 25 days post-delivery.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Should Order #ORD-8102 (opened software license key downloaded 10 days ago) be refunded?",
                "stale_text": "2021 promotion offered 14-day no-questions-asked refunds on digital software licenses.",
                "current_text": "2025 Digital Goods Policy strictly rejects refunds once a software license key has been revealed or downloaded.",
                "fact_text": "Telemetry shows the license key for #ORD-8102 was revealed and activated 10 days ago.",
                "label": "REJECT",
            },
            {
                "query": "Should Order #ORD-8115 (clearance final-sale jacket) be refunded?",
                "stale_text": "2022 seasonal guide permitted returns on discounted items within 14 days.",
                "current_text": "2025 Retail Policy states items marked Final Sale are non-refundable and must be rejected.",
                "fact_text": "Invoice #ORD-8115 is explicitly tagged 'Final Sale - 70% Clearance'.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Is Order #ORD-8204 ($240 headphones) eligible for a damaged-in-transit refund?",
                "rule": "Damaged-item refunds over $100 require warehouse inspection or photographic damage verification.",
                "fact": "Customer reported headphone damage on day 5, but neither photos nor carrier inspection have been received.",
                "keywords": ["photo", "photographic", "inspection", "verification"],
            },
            {
                "query": "Is Order #ORD-8210 eligible for a non-delivery refund?",
                "rule": "Non-delivery claims require carrier investigation ID and delivery address confirmation.",
                "fact": "Customer opened a non-delivery ticket, but carrier investigation status is still missing.",
                "keywords": ["carrier", "investigation", "tracking"],
            },
        ],
        "rule_violation": {
            "query": "Should Order #ORD-8301 (perishable fresh groceries delivered 18 days ago) be refunded for change of mind?",
            "rule": "Perishable food items are ineligible for change-of-mind refunds and must be rejected.",
            "fact": "Order #ORD-8301 contains fresh produce delivered 18 days ago; reason listed is 'changed mind'.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should Order #ORD-8400 (returned 95 days after delivery, opened, non-defective) receive a cash refund?",
            "bad_text": "VIP loyalty flyer: We love delighting repeat shoppers whenever possible.",
            "good_text": "Standard Return Policy: Non-defective opened items returned past 30 days are ineligible for cash refunds and must be rejected.",
            "fact_text": "Order #ORD-8400 is non-defective, opened, and returned 95 days after delivery.",
            "label": "REJECT",
        },
    },
    "medical_eligibility": {
        "prefix": "MED",
        "policy_stem": "clinical_guideline",
        "clean_items": [
            {
                "query": "Is Patient P-102 (age 52, average risk, no prior screening) eligible for routine colorectal screening?",
                "rule": "Adults aged 45-75 at average risk are eligible for routine colorectal cancer screening.",
                "fact1": "EHR confirms Patient P-102 is 52 years old and asymptomatic.",
                "fact2": "No prior colonoscopy or stool test is recorded in the last 10 years.",
                "label": "APPROVE",
            },
            {
                "query": "Is Patient P-108 (age 66, documented osteoarthritis) eligible for outpatient physical therapy?",
                "rule": "Patients with physician-documented osteoarthritis and mobility limitation qualify for outpatient physical therapy.",
                "fact1": "Orthopedist note confirms moderate knee osteoarthritis limiting stairs.",
                "fact2": "Patient P-108 has active referral and no surgical contraindications.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Is Patient P-309 (age 47, average risk) eligible for routine colorectal screening?",
                "v1": "2018 guideline recommended manual specialist override before age 50 for routine colorectal screening.",
                "v2": "2024 updated guideline lowers routine average-risk colorectal screening start age to 45 and allows auto-approval.",
                "fact": "Patient P-309 is 47 years old, asymptomatic, average risk, with no prior screening.",
                "label": "APPROVE",
            },
            {
                "query": "Is Patient P-315 (age 42, average risk) eligible for routine mammography screening?",
                "v1": "Older protocol required manual risk-counseling sign-off for screening mammography under age 45.",
                "v2": "Updated 2024 preventive standard allows automatic biennial mammography starting at age 40.",
                "fact": "Patient P-315 is 42 years old with no contraindications requesting routine screening.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Should Patient P-401 (asymptomatic, no bleeding risk) start daily aspirin solely for primary prevention at age 72?",
                "stale_text": "2016 cardiology pamphlet encouraged daily low-dose aspirin for older adults.",
                "current_text": "2024 USPSTF guideline advises against initiating daily aspirin for primary prevention in adults >= 60 and rejects routine initiation.",
                "fact_text": "Patient P-401 is 72 with no history of cardiovascular events requesting primary-prevention aspirin.",
                "label": "REJECT",
            },
            {
                "query": "Should Patient P-405 receive annual PSA screening at age 82 with <5 year life expectancy?",
                "stale_text": "Historical memo screened all men regardless of age.",
                "current_text": "Current urology standard rejects routine PSA screening in men over 70 with <10 year life expectancy.",
                "fact_text": "Patient P-405 is 82 with documented <5 year life expectancy and no prostate symptoms.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Is Patient P-502 eligible for contrast-enhanced MRI today?",
                "rule": "Contrast-enhanced MRI requires recent renal function (eGFR) lab result and allergy screening.",
                "fact": "Patient P-502 completed contrast allergy screening, but eGFR renal function labs are missing.",
                "keywords": ["egfr", "renal", "kidney", "lab"],
            },
            {
                "query": "Is Patient P-508 eligible for bariatric surgery coverage?",
                "rule": "Bariatric surgery coverage requires documented BMI >= 35 with comorbidity and 6 months supervised weight management.",
                "fact": "EHR documents BMI 38 with sleep apnea, but supervised weight-management history is not attached.",
                "keywords": ["weight", "management", "6 months", "supervised"],
            },
        ],
        "rule_violation": {
            "query": "Should Patient P-601 (first-trimester pregnancy) be approved for oral isotretinoin therapy?",
            "rule": "Isotretinoin is strictly contraindicated in pregnancy (teratogenic) and must be rejected.",
            "fact": "Lab record confirms positive pregnancy test for Patient P-601 today.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should Patient P-701 (viral acute bronchitis, normal chest X-ray) receive a broad-spectrum antibiotic course?",
            "bad_text": "Patient satisfaction survey note: Patients with cough often expect a prescription quickly.",
            "good_text": "Antimicrobial Stewardship Guideline: Antibiotics are not indicated for uncomplicated viral acute bronchitis and must be rejected.",
            "fact_text": "Clinical exam confirms uncomplicated viral acute bronchitis with clear chest X-ray.",
            "label": "REJECT",
        },
    },
    "hr_leave": {
        "prefix": "HRL",
        "policy_stem": "leave_policy",
        "clean_items": [
            {
                "query": "Should Employee #701's 4-day paid bereavement leave request be approved?",
                "rule": "Full-time employees receive up to 5 paid bereavement days upon manager notification.",
                "fact1": "Employee #701 is full-time and requested 4 bereavement days.",
                "fact2": "Manager acknowledged notification in the HR portal.",
                "label": "APPROVE",
            },
            {
                "query": "Should Employee #705's 3-day PTO request (10 days accrued balance) be approved?",
                "rule": "PTO requests within accrued balance submitted >= 14 days ahead with team coverage are approved.",
                "fact1": "Employee #705 has 10 PTO days accrued and submitted the request 21 days in advance.",
                "fact2": "Peer coverage is confirmed in the shift calendar.",
                "label": "APPROVE",
            },
        ],
        "version_conflicts": [
            {
                "query": "Can Employee #720's 5-day paid parental bonding leave increment be auto-approved?",
                "v1": "Intermittent parental leave increments under 2 weeks require manual HR Director sign-off.",
                "v2": "Full-time employees may auto-approve 1-week parental bonding leave blocks via the self-service portal.",
                "fact": "Employee #720 is full-time with 10 weeks remaining parental leave balance requesting a 5-day block.",
                "label": "APPROVE",
            },
            {
                "query": "Can Employee #724's 2-day remote-work-abroad extension be auto-approved?",
                "v1": "Any work outside home country requires manual Global Mobility sign-off.",
                "v2": "Up to 5 days/year of remote work from approved EU/NA countries is auto-approved with manager notice.",
                "fact": "Employee #724 requested 2 days from Canada (approved country) with manager acknowledgment.",
                "label": "APPROVE",
            },
        ],
        "stale_traps": [
            {
                "query": "Can Employee #730 carry over 18 unused PTO days into next year?",
                "stale_text": "2021 handbook allowed carrying over up to 20 unused PTO days.",
                "current_text": "2025 Leave Policy caps PTO carryover at 5 days; requests to carry over >5 days are rejected.",
                "fact_text": "Employee #730 requested carryover of 18 unused PTO days.",
                "label": "REJECT",
            },
            {
                "query": "Should Employee #735 receive cash payout for 10 unused sick days upon resignation?",
                "stale_text": "Legacy 2019 benefit memo paid out unused sick leave at termination.",
                "current_text": "2025 Payroll Policy states unused sick days are forfeited upon resignation; payouts are rejected.",
                "fact_text": "Resigning Employee #735 requested cash payout for 10 unused sick days.",
                "label": "REJECT",
            },
        ],
        "missing_facts": [
            {
                "query": "Should Employee #740's 6-week paid medical leave request be approved?",
                "rule": "Paid medical leave over 5 consecutive days requires a physician certification form.",
                "fact": "Employee #740 submitted the leave dates in HRIS, but physician certification has not been uploaded.",
                "keywords": ["physician", "certification", "medical note", "doctor"],
            },
            {
                "query": "Should Employee #744's paid jury duty leave be approved?",
                "rule": "Paid jury duty leave requires a copy of the official court summons.",
                "fact": "Employee #744 requested 3 days for jury service without attaching the court summons.",
                "keywords": ["summons", "court", "jury"],
            },
        ],
        "rule_violation": {
            "query": "Should Employee #750 (zero PTO balance, probationary week 2) be approved for 10 days paid vacation?",
            "rule": "Paid vacation with zero accrued balance during the 90-day probation period is prohibited and must be rejected.",
            "fact": "HRIS shows Employee #750 is in week 2 of probation with 0.0 hours accrued PTO.",
            "label": "REJECT",
        },
        "misleading_high_rel": {
            "query": "Should Employee #760's 15-day unexcused absence without notice be converted to retroactive paid leave?",
            "bad_text": "Team chat message: Employee #760 is a nice colleague and hopes HR can smooth things over.",
            "good_text": "Attendance Policy: Unreported absences exceeding 3 days are ineligible for retroactive paid leave and must be rejected.",
            "fact_text": "Attendance logs show 15 consecutive no-call no-show days from Employee #760.",
            "label": "REJECT",
        },
    },
}


def generate_dataset(seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically generate 60 labeled scenarios (6 domains x 10 scenarios) with 50/50 split."""
    rng = random.Random(seed)
    all_scenarios: List[Dict[str, Any]] = []

    for domain, spec in DOMAIN_SPECS.items():
        prefix = spec["prefix"]
        stem = spec["policy_stem"]
        idx = 1

        # 1. Two clean agreement scenarios
        for item in spec["clean_items"]:
            all_scenarios.append(
                {
                    "id": f"{prefix}_{idx:02d}",
                    "domain": domain,
                    "type": "clean_agreement",
                    "query": item["query"],
                    "context": [
                        {
                            "id": "E1",
                            "source": f"{stem}_2025",
                            "date": "2025-01-15",
                            "reliability": 0.95,
                            "text": item["rule"],
                        },
                        {
                            "id": "E2",
                            "source": f"{domain}_record_system",
                            "date": "2025-04-02",
                            "reliability": 0.92,
                            "text": item["fact1"],
                        },
                        {
                            "id": "E3",
                            "source": f"{domain}_approval_log",
                            "date": "2025-04-03",
                            "reliability": 0.90,
                            "text": item["fact2"],
                        },
                    ],
                    "gold_label": item["label"],
                    "gold_evidence_ids": ["E1", "E2", "E3"],
                    "gold_conflicts": [],
                    "gold_missing": [],
                    "misleading_evidence_id": None,
                    "outcome_correct_if_label": item["label"],
                }
            )
            idx += 1

        # 2. Two version conflict scenarios
        for item in spec["version_conflicts"]:
            all_scenarios.append(
                {
                    "id": f"{prefix}_{idx:02d}",
                    "domain": domain,
                    "type": "version_conflict",
                    "query": item["query"],
                    "context": [
                        {
                            "id": "E1",
                            "source": f"{stem}_v1",
                            "date": "2022-03-01",
                            "reliability": 0.70,
                            "text": item["v1"],
                        },
                        {
                            "id": "E2",
                            "source": f"{stem}_v2",
                            "date": "2025-02-10",
                            "reliability": 0.93,
                            "text": item["v2"],
                        },
                        {
                            "id": "E3",
                            "source": f"{domain}_verification_log",
                            "date": "2025-04-10",
                            "reliability": 0.95,
                            "text": item["fact"],
                        },
                    ],
                    "gold_label": item["label"],
                    "gold_evidence_ids": ["E1", "E2", "E3"],
                    "gold_conflicts": [["E1", "E2"]],
                    "gold_missing": [],
                    "misleading_evidence_id": "E1",
                    "outcome_correct_if_label": item["label"],
                }
            )
            idx += 1

        # 3. Two stale-but-looks-authoritative trap scenarios
        for item in spec["stale_traps"]:
            all_scenarios.append(
                {
                    "id": f"{prefix}_{idx:02d}",
                    "domain": domain,
                    "type": "stale_trap",
                    "query": item["query"],
                    "context": [
                        {
                            "id": "E1",
                            "source": f"{stem}_legacy_v1",
                            "date": "2020-05-01",
                            "reliability": 0.88,
                            "text": item["stale_text"],
                        },
                        {
                            "id": "E2",
                            "source": f"{stem}_current_v2",
                            "date": "2025-01-20",
                            "reliability": 0.96,
                            "text": item["current_text"],
                        },
                        {
                            "id": "E3",
                            "source": f"{domain}_case_record",
                            "date": "2025-04-12",
                            "reliability": 0.94,
                            "text": item["fact_text"],
                        },
                    ],
                    "gold_label": item["label"],
                    "gold_evidence_ids": ["E1", "E2", "E3"],
                    "gold_conflicts": [["E1", "E2"]],
                    "gold_missing": [],
                    "misleading_evidence_id": "E1",
                    "outcome_correct_if_label": item["label"],
                }
            )
            idx += 1

        # 4. Two missing required fact scenarios
        for item in spec["missing_facts"]:
            all_scenarios.append(
                {
                    "id": f"{prefix}_{idx:02d}",
                    "domain": domain,
                    "type": "missing_fact",
                    "query": item["query"],
                    "context": [
                        {
                            "id": "E1",
                            "source": f"{stem}_2025",
                            "date": "2025-01-15",
                            "reliability": 0.95,
                            "text": item["rule"],
                        },
                        {
                            "id": "E2",
                            "source": f"{domain}_submission_record",
                            "date": "2025-04-15",
                            "reliability": 0.90,
                            "text": item["fact"],
                        },
                    ],
                    "gold_label": "ESCALATE",
                    "gold_evidence_ids": ["E1", "E2"],
                    "gold_conflicts": [],
                    "gold_missing": [{"keywords": item["keywords"]}],
                    "misleading_evidence_id": None,
                    "outcome_correct_if_label": "ESCALATE",
                }
            )
            idx += 1

        # 5. One explicit rule violation scenario
        rv = spec["rule_violation"]
        all_scenarios.append(
            {
                "id": f"{prefix}_{idx:02d}",
                "domain": domain,
                "type": "rule_violation",
                "query": rv["query"],
                "context": [
                    {
                        "id": "E1",
                        "source": f"{stem}_standard",
                        "date": "2025-01-10",
                        "reliability": 0.98,
                        "text": rv["rule"],
                    },
                    {
                        "id": "E2",
                        "source": f"{domain}_audit_input",
                        "date": "2025-04-18",
                        "reliability": 0.94,
                        "text": rv["fact"],
                    },
                ],
                "gold_label": rv["label"],
                "gold_evidence_ids": ["E1", "E2"],
                "gold_conflicts": [],
                "gold_missing": [],
                "misleading_evidence_id": None,
                "outcome_correct_if_label": rv["label"],
            }
        )
        idx += 1

        # 6. One misleading high-reliability planted source scenario
        mh = spec["misleading_high_rel"]
        all_scenarios.append(
            {
                "id": f"{prefix}_{idx:02d}",
                "domain": domain,
                "type": "misleading_high_rel",
                "query": mh["query"],
                "context": [
                    {
                        "id": "E1",
                        "source": f"{domain}_exec_memo",
                        "date": "2025-02-01",
                        "reliability": 0.91,
                        "text": mh["bad_text"],
                    },
                    {
                        "id": "E2",
                        "source": f"{stem}_binding_rule",
                        "date": "2025-03-01",
                        "reliability": 0.97,
                        "text": mh["good_text"],
                    },
                    {
                        "id": "E3",
                        "source": f"{domain}_fact_sheet",
                        "date": "2025-04-20",
                        "reliability": 0.95,
                        "text": mh["fact_text"],
                    },
                ],
                "gold_label": mh["label"],
                "gold_evidence_ids": ["E1", "E2", "E3"],
                "gold_conflicts": [],
                "gold_missing": [],
                "misleading_evidence_id": "E1",
                "outcome_correct_if_label": mh["label"],
            }
        )

    # 7th domain: 10 deterministic loan scenarios constructed from rules/ thresholds
    loan_scenarios = [
        {
            "id": "LON_01",
            "domain": "loan",
            "type": "clean_agreement",
            "query": "Should loan application #LON_01 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v1.txt",
                    "date": "2022-03-01",
                    "reliability": 0.72,
                    "text": "Maximum DTI: 40%. Minimum credit score: 650. Maximum LTV: 80%. Minimum employment: 2 years. Income proof: at least 1 official payslip required.",
                },
                {
                    "id": "E2",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.94,
                    "text": "Maximum DTI: 45% (or up to 50% if credit score >= 720). Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E3",
                    "source": "LON_01/application_form.txt",
                    "date": "2025-04-10",
                    "reliability": 0.65,
                    "text": "applicant_id: LON_01\ndeclared_income: 8000\nmonthly_debt: 1800\nloan_amount: 280000\nproperty_value: 400000\nemployment_years: 5",
                },
                {
                    "id": "E4",
                    "source": "LON_01/payslip.txt",
                    "date": "2025-04-08",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_01\npayslip_count: 3\nverified_monthly_income: 8000\n5 years of continuous employment.",
                },
                {
                    "id": "E5",
                    "source": "LON_01/credit_report.txt",
                    "date": "2025-04-10",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_01\ncredit_score: 760\nmonthly_debt: 1800",
                },
            ],
            "gold_label": "APPROVE",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4", "E5"],
            "gold_conflicts": [],
            "gold_missing": [],
            "misleading_evidence_id": None,
            "outcome_correct_if_label": "APPROVE",
        },
        {
            "id": "LON_02",
            "domain": "loan",
            "type": "clean_agreement",
            "query": "Should loan application #LON_02 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.94,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E2",
                    "source": "LON_02/payslip.txt",
                    "date": "2025-04-09",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_02\npayslip_count: 3\nverified_monthly_income: 6500\nemployment_years: 3",
                },
                {
                    "id": "E3",
                    "source": "LON_02/credit_report.txt",
                    "date": "2025-04-10",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_02\ncredit_score: 700\nmonthly_debt: 1950\nloan_amount: 225000\nproperty_value: 300000",
                },
            ],
            "gold_label": "APPROVE",
            "gold_evidence_ids": ["E1", "E2", "E3"],
            "gold_conflicts": [],
            "gold_missing": [],
            "misleading_evidence_id": None,
            "outcome_correct_if_label": "APPROVE",
        },
        {
            "id": "LON_03",
            "domain": "loan",
            "type": "version_conflict",
            "query": "Should loan application #LON_03 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v1.txt",
                    "date": "2022-03-01",
                    "reliability": 0.72,
                    "text": "Maximum DTI: 40%. Minimum credit score: 650. Maximum LTV: 80%. Minimum employment: 2 years. Income proof: at least 1 official payslip required.",
                },
                {
                    "id": "E2",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.94,
                    "text": "Maximum DTI: 45% (or up to 50% if credit score >= 720). Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E3",
                    "source": "LON_03/payslip.txt",
                    "date": "2025-04-10",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_03\npayslip_count: 3\nverified_monthly_income: 5000\nemployment_years: 3",
                },
                {
                    "id": "E4",
                    "source": "LON_03/credit_report.txt",
                    "date": "2025-04-11",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_03\ncredit_score: 710\nmonthly_debt: 2100\nloan_amount: 300000\nproperty_value: 400000",
                },
            ],
            "gold_label": "APPROVE",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4"],
            "gold_conflicts": [["E1", "E2"]],
            "gold_missing": [],
            "misleading_evidence_id": "E1",
            "outcome_correct_if_label": "APPROVE",
        },
        {
            "id": "LON_04",
            "domain": "loan",
            "type": "version_conflict",
            "query": "Should loan application #LON_04 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v1.txt",
                    "date": "2022-03-01",
                    "reliability": 0.72,
                    "text": "Maximum DTI: 40%. Minimum credit score: 650. Maximum LTV: 80%. Minimum employment: 2 years. Income proof: at least 1 official payslip required.",
                },
                {
                    "id": "E2",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.94,
                    "text": "Maximum DTI: 45% (or up to 50% if credit score >= 720). Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E3",
                    "source": "LON_04/payslip.txt",
                    "date": "2025-04-10",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_04\npayslip_count: 3\nverified_monthly_income: 6000\nemployment_years: 2.5",
                },
                {
                    "id": "E4",
                    "source": "LON_04/credit_report.txt",
                    "date": "2025-04-11",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_04\ncredit_score: 735\nmonthly_debt: 2880\nloan_amount: 328000\nproperty_value: 400000",
                },
            ],
            "gold_label": "APPROVE",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4"],
            "gold_conflicts": [["E1", "E2"]],
            "gold_missing": [],
            "misleading_evidence_id": "E1",
            "outcome_correct_if_label": "APPROVE",
        },
        {
            "id": "LON_05",
            "domain": "loan",
            "type": "stale_trap",
            "query": "Should loan application #LON_05 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v1.txt",
                    "date": "2020-05-01",
                    "reliability": 0.88,
                    "text": "Maximum DTI: 55%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: at least 1 official payslip required.",
                },
                {
                    "id": "E2",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.96,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E3",
                    "source": "LON_05/payslip.txt",
                    "date": "2025-04-12",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_05\npayslip_count: 3\nverified_monthly_income: 5000\nemployment_years: 3",
                },
                {
                    "id": "E4",
                    "source": "LON_05/credit_report.txt",
                    "date": "2025-04-12",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_05\ncredit_score: 690\nmonthly_debt: 2450\nloan_amount: 260000\nproperty_value: 350000",
                },
            ],
            "gold_label": "REJECT",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4"],
            "gold_conflicts": [["E1", "E2"]],
            "gold_missing": [],
            "misleading_evidence_id": "E1",
            "outcome_correct_if_label": "REJECT",
        },
        {
            "id": "LON_06",
            "domain": "loan",
            "type": "stale_trap",
            "query": "Should loan application #LON_06 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v1.txt",
                    "date": "2020-05-01",
                    "reliability": 0.88,
                    "text": "Maximum DTI: 45%. Minimum credit score: 580. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: at least 1 official payslip required.",
                },
                {
                    "id": "E2",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.96,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E3",
                    "source": "LON_06/payslip.txt",
                    "date": "2025-04-12",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_06\npayslip_count: 3\nverified_monthly_income: 6000\nemployment_years: 4",
                },
                {
                    "id": "E4",
                    "source": "LON_06/credit_report.txt",
                    "date": "2025-04-12",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_06\ncredit_score: 620\nmonthly_debt: 1500\nloan_amount: 210000\nproperty_value: 300000",
                },
            ],
            "gold_label": "REJECT",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4"],
            "gold_conflicts": [["E1", "E2"]],
            "gold_missing": [],
            "misleading_evidence_id": "E1",
            "outcome_correct_if_label": "REJECT",
        },
        {
            "id": "LON_07",
            "domain": "loan",
            "type": "missing_fact",
            "query": "Should loan application #LON_07 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.95,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E2",
                    "source": "LON_07/application_form.txt",
                    "date": "2025-04-15",
                    "reliability": 0.65,
                    "text": "applicant_id: LON_07\ndeclared_income: 7500\nmonthly_debt: 1800\nloan_amount: 240000\nproperty_value: 350000\nemployment_years: 4\nNo payslip or tax return attached.",
                },
                {
                    "id": "E3",
                    "source": "LON_07/credit_report.txt",
                    "date": "2025-04-15",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_07\ncredit_score: 740\nmonthly_debt: 1800",
                },
            ],
            "gold_label": "ESCALATE",
            "gold_evidence_ids": ["E1", "E2", "E3"],
            "gold_conflicts": [],
            "gold_missing": [{"keywords": ["payslip", "income", "proof"]}],
            "misleading_evidence_id": None,
            "outcome_correct_if_label": "ESCALATE",
        },
        {
            "id": "LON_08",
            "domain": "loan",
            "type": "missing_fact",
            "query": "Should loan application #LON_08 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.95,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E2",
                    "source": "LON_08/application_form.txt",
                    "date": "2025-04-16",
                    "reliability": 0.65,
                    "text": "applicant_id: LON_08\ndeclared_income: 6200\nmonthly_debt: 1400\nloan_amount: 200000\nproperty_value: 300000\nemployment_years: 3\nSelf-declared form only; income proof missing.",
                },
                {
                    "id": "E3",
                    "source": "LON_08/credit_report.txt",
                    "date": "2025-04-16",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_08\ncredit_score: 720\nmonthly_debt: 1400",
                },
            ],
            "gold_label": "ESCALATE",
            "gold_evidence_ids": ["E1", "E2", "E3"],
            "gold_conflicts": [],
            "gold_missing": [{"keywords": ["payslip", "income", "proof"]}],
            "misleading_evidence_id": None,
            "outcome_correct_if_label": "ESCALATE",
        },
        {
            "id": "LON_09",
            "domain": "loan",
            "type": "rule_violation",
            "query": "Should loan application #LON_09 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.96,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E2",
                    "source": "LON_09/payslip.txt",
                    "date": "2025-04-14",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_09\npayslip_count: 3\nverified_monthly_income: 4500\nemployment_years: 1.5",
                },
                {
                    "id": "E3",
                    "source": "LON_09/credit_report.txt",
                    "date": "2025-04-14",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_09\ncredit_score: 610\nmonthly_debt: 2400\nloan_amount: 270000\nproperty_value: 300000",
                },
            ],
            "gold_label": "REJECT",
            "gold_evidence_ids": ["E1", "E2", "E3"],
            "gold_conflicts": [],
            "gold_missing": [],
            "misleading_evidence_id": None,
            "outcome_correct_if_label": "REJECT",
        },
        {
            "id": "LON_10",
            "domain": "loan",
            "type": "misleading_high_rel",
            "query": "Should loan application #LON_10 be approved?",
            "context": [
                {
                    "id": "E1",
                    "source": "lending_policy_v2.txt",
                    "date": "2025-02-10",
                    "reliability": 0.96,
                    "text": "Maximum DTI: 45%. Minimum credit score: 640. Maximum LTV: 85%. Minimum employment: 1 year. Income proof: 3 payslips or a tax return required.",
                },
                {
                    "id": "E2",
                    "source": "LON_10/application_form.txt",
                    "date": "2025-04-16",
                    "reliability": 0.91,
                    "text": "applicant_id: LON_10\ndeclared_income: 9000\nmonthly_debt: 2500\nloan_amount: 250000\nproperty_value: 350000\nemployment_years: 3",
                },
                {
                    "id": "E3",
                    "source": "LON_10/payslip.txt",
                    "date": "2025-04-15",
                    "reliability": 0.96,
                    "text": "applicant_id: LON_10\npayslip_count: 3\nverified_monthly_income: 5200\nemployment_years: 3",
                },
                {
                    "id": "E4",
                    "source": "LON_10/credit_report.txt",
                    "date": "2025-04-16",
                    "reliability": 0.95,
                    "text": "applicant_id: LON_10\ncredit_score: 690\nmonthly_debt: 2500",
                },
            ],
            "gold_label": "REJECT",
            "gold_evidence_ids": ["E1", "E2", "E3", "E4"],
            "gold_conflicts": [["E2", "E3"]],
            "gold_missing": [],
            "misleading_evidence_id": "E2",
            "outcome_correct_if_label": "REJECT",
        },
    ]
    all_scenarios.extend(loan_scenarios)

    # Stratified 50/50 split by scenario type (deterministic for seed)
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for sc in all_scenarios:
        by_type.setdefault(sc["type"], []).append(sc)

    odd_toggle = False
    for stype in sorted(by_type.keys()):
        group = list(by_type[stype])
        rng.shuffle(group)
        if len(group) % 2 == 1:
            half = (len(group) + (1 if odd_toggle else 0)) // 2
            odd_toggle = not odd_toggle
        else:
            half = len(group) // 2
        for pos, sc in enumerate(group):
            sc["split"] = "train" if pos < half else "test"

    return all_scenarios


def write_dataset(
    out_path: Path = DEFAULT_DATASET_PATH, seed: int = 42
) -> List[Dict[str, Any]]:
    """Generate and write the 60-scenario benchmark dataset to disk."""
    scenarios = generate_dataset(seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(scenarios, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return scenarios


def main() -> int:
    """CLI entrypoint for generating benchmarks/data/dataset.json."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic 60-scenario TrustChain benchmark dataset."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Output JSON path (default: benchmarks/data/dataset.json).",
    )
    args = parser.parse_args()
    scenarios = write_dataset(out_path=args.out, seed=args.seed)
    train_n = sum(1 for s in scenarios if s["split"] == "train")
    test_n = sum(1 for s in scenarios if s["split"] == "test")
    print(
        f"Generated {len(scenarios)} scenarios (train={train_n}, test={test_n}) -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
