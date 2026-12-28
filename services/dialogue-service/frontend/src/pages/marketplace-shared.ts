import type { BusinessOffer } from '@/types/api'

export function valueOrDash(value: unknown): string {
  if (value === null || value === undefined || value === '') return '-'
  return String(value)
}

/**
 * Display guard for the sector label.
 *
 * Historical offers can carry a polluted `source_sector` (the chat slot filler
 * captured a whole multi-field message). The backend now sanitizes both at
 * write and read time; this guard is defense in depth for cached payloads.
 */
const SECTOR_POLLUTION_MARKERS = [
  'type de partenariat',
  'description du besoin',
  'profil du partenaire',
  'confidentialite',
  'confidentialité',
  'zone cible',
  'budget',
  'duree du partenariat',
  'durée du partenariat',
  'certifications requises',
]

export function cleanSector(value?: string | null): string | null {
  const text = (value ?? '').replace(/\s+/g, ' ').trim()
  if (!text) return null
  const lowered = text.toLowerCase()
  let cut = text.length
  for (const marker of SECTOR_POLLUTION_MARKERS) {
    const index = lowered.indexOf(marker)
    if (index === 0) return null
    if (index > 0 && index < cut) cut = index
  }
  let cleaned = text.slice(0, cut).replace(/[\s,;:.·|-]+$/, '')
  if (cleaned.length > 90) {
    cleaned = cleaned.slice(0, 90).replace(/\s+\S*$/, '')
  }
  return cleaned.trim() || null
}

/** Standard upload set used when the offer publishes no RFP checklist. */
export const ATTACHMENT_CATEGORIES = [
  { key: 'presentation', label: "Presentation de l'entreprise" },
  { key: 'references', label: 'References clients' },
  { key: 'certifications', label: 'Fichiers de certification' },
  { key: 'proposal', label: 'Proposition commerciale' },
] as const

export interface SubmissionPiece {
  key: string
  label: string
}

function pieceKey(label: string, index: number): string {
  const slug = label
    .toLowerCase()
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
  return slug || `piece-${index + 1}`
}

/**
 * The upload checklist for one offer, in priority order:
 * 1. the exact documents published inside the RFP (dynamic, offer-specific)
 * 2. the standard set when an RFP exists without an extractable list
 * 3. the same standard set as a light default without RFP
 */
export function buildSubmissionPieces(offer: BusinessOffer): SubmissionPiece[] {
  const fromRfp = (offer.rfp_required_documents ?? []).filter(
    (item) => item && item.trim(),
  )
  if (offer.has_public_rfp && fromRfp.length) {
    return fromRfp.map((label, index) => ({
      // The human label doubles as the attachment category so the owner-side
      // review shows exactly which expected piece each file answers.
      key: pieceKey(label, index),
      label: label.trim(),
    }))
  }
  return ATTACHMENT_CATEGORIES.map((item) => ({ key: item.key, label: item.label }))
}

/** One-sentence public lead for the announcement hero and teaser cards. */
export function buildPublicAnnouncementLead(offer: BusinessOffer): string {
  const owner = offer.requester_enterprise_name || 'Une entreprise'
  const partner = offer.partner_type || 'partenaire'
  const zone = offer.target_zone ? ` a ${offer.target_zone}` : ''
  const sector = cleanSector(offer.source_sector)
  const focus = sector ? `autour de ${sector}` : 'sur son developpement commercial'
  return `${owner} recherche un ${partner}${zone} pour une cooperation ${focus}.`
}

/** "Besoin operationnel" block body for the public announcement page. */
export function buildOperationalNeed(offer: BusinessOffer): string {
  if (offer.summary?.trim()) return offer.summary.trim()
  const partner = offer.partner_type || 'partenaire'
  const zone = offer.target_zone || 'zone a preciser'
  const sector = cleanSector(offer.source_sector) || 'son activite principale'
  return `Recherche d'un ${partner} dans la zone ${zone} pour accompagner ${sector}.`
}

/** "Profil recherche" block body for the public announcement page. */
export function buildPartnerProfile(offer: BusinessOffer): string {
  const partner = offer.partner_type || 'partenaire'
  const partnerSector =
    offer.partner_sector_requirement || 'meme secteur ou secteur complementaire'
  const size = offer.partner_size_preference
    ? ` Une taille de structure ${offer.partner_size_preference} est privilegiee.`
    : ''
  return `Profil vise : ${partner}, prioritairement actif dans ${partnerSector}.${size}`
}
