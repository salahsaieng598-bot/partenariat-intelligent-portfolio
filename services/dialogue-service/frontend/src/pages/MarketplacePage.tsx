import { useEffect, useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  ArrowRight,
  Building2,
  CalendarDays,
  Clock3,
  Download,
  FileText,
  MapPin,
  Search,
  Sparkles,
  Store,
  Wallet,
  type LucideIcon,
} from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  EmptyState,
  InitialsAvatar,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { useBusinessWorkspace } from '@/hooks/useBusinessWorkspace'
import { FastApiClient } from '@/lib/api'
import type { BusinessOffer, EnterpriseProfile } from '@/types/api'
import { cn } from '@/lib/utils'

import { cleanSector } from './marketplace-shared'

/** Simple profile-based recommendation: partnership type, zone, or sector overlap. */
function isRecommendedFor(offer: BusinessOffer, profile: EnterpriseProfile): boolean {
  const partnerType = (offer.partner_type ?? '').toLowerCase()
  const targetZone = (offer.target_zone ?? '').toLowerCase()
  const sector = (cleanSector(offer.source_sector) ?? '').toLowerCase()

  const typeMatch = profile.partnership_types.some(
    (item) => partnerType && (partnerType.includes(item.toLowerCase()) || item.toLowerCase().includes(partnerType)),
  )
  const zoneMatch = profile.zones.some(
    (zone) => targetZone && targetZone.includes(zone.toLowerCase()),
  )
  const profileSector = (profile.sector ?? '').toLowerCase()
  const sectorMatch = Boolean(
    profileSector &&
      sector &&
      profileSector
        .split(/\s+/)
        .filter((word) => word.length > 4)
        .some((word) => sector.includes(word)),
  )
  return typeMatch || zoneMatch || sectorMatch
}

export function MarketplacePage(props: { authToken: string | null }) {
  const workspace = useBusinessWorkspace(props.authToken)
  const client = useMemo(() => new FastApiClient(), [])
  const [rfpDownloadId, setRfpDownloadId] = useState<string | null>(null)
  const [profile, setProfile] = useState<EnterpriseProfile | null>(null)
  const [searchParams, setSearchParams] = useSearchParams()
  const view = searchParams.get('vue') === 'recommandees' ? 'recommandees' : 'ouvertes'

  useEffect(() => {
    if (!props.authToken) return
    client
      .getMyEnterprise(props.authToken)
      .then(setProfile)
      .catch(() => setProfile(null))
  }, [client, props.authToken])

  const recommended = useMemo(() => {
    if (!profile) return []
    return workspace.marketplace.filter((offer) => isRecommendedFor(offer, profile))
  }, [workspace.marketplace, profile])

  const handleDownloadRfpPdf = async (offer: BusinessOffer) => {
    setRfpDownloadId(offer.offre_id)
    try {
      const rfp = await client.getMarketplaceOfferRfp(offer.offre_id, props.authToken)
      const { blob, filename } = await client.downloadDocumentPdf(
        {
          doc_type: rfp.doc_type,
          document: rfp.document_text,
          metadata: rfp.metadata,
          context: rfp.context,
        },
        props.authToken,
      )
      triggerBlobDownload(blob, filename)
      toast.success('Le RFP a ete prepare pour telechargement.')
    } catch (caught) {
      const message =
        caught instanceof Error ? caught.message : "Le RFP n'a pas pu etre telecharge."
      toast.error(message)
    } finally {
      setRfpDownloadId(null)
    }
  }

  const shownOffers = view === 'recommandees' ? recommended : workspace.marketplace

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Marche"
        title="Opportunites externes"
        description="Trois entrees : les offres ouvertes aux candidatures, l'annuaire des entreprises, et les opportunites recommandees selon votre profil."
        aside={<StatusBadge tone="accent">Candidature partenaire</StatusBadge>}
      />

      {/* Market hub: open offers / directory / recommended */}
      <div className="grid gap-3 sm:grid-cols-3">
        <MarketHubTile
          icon={Store}
          label="Offres ouvertes"
          caption={`${workspace.marketplace.length} annonce(s) publiee(s)`}
          active={view === 'ouvertes'}
          onClick={() => setSearchParams({})}
        />
        <MarketHubTile
          icon={Sparkles}
          label="Opportunites recommandees"
          caption={
            profile
              ? `${recommended.length} correspondance(s) avec votre profil`
              : 'Basees sur le profil de votre entreprise'
          }
          active={view === 'recommandees'}
          onClick={() => setSearchParams({ vue: 'recommandees' })}
        />
        <Link
          to="/annuaire"
          className="border-border bg-card hover:border-primary/40 flex items-center gap-3 rounded-xl border p-4 transition-colors"
        >
          <div className="bg-primary/10 text-primary flex size-9 items-center justify-center rounded-lg">
            <Search className="size-4" />
          </div>
          <div className="min-w-0">
            <p className="text-sm font-semibold">Annuaire</p>
            <p className="text-muted-foreground truncate text-xs">
              Toutes les entreprises de la plateforme
            </p>
          </div>
          <ArrowRight className="text-muted-foreground ml-auto size-4" />
        </Link>
      </div>

      <SectionCard
        title={
          view === 'recommandees'
            ? 'Opportunites recommandees pour votre entreprise'
            : 'Offres ouvertes aux candidatures'
        }
        subtitle={
          view === 'recommandees'
            ? 'Selection simple basee sur votre secteur, vos zones et vos types de partenariat declares.'
            : "Ouvrez l'annonce publique pour le detail complet, puis candidatez depuis la page dediee."
        }
      >
        {workspace.marketplacePending ? (
          <p className="text-muted-foreground text-sm">Chargement du marche...</p>
        ) : shownOffers.length === 0 ? (
          view === 'recommandees' ? (
            <EmptyState
              icon={<Sparkles className="size-6" />}
              title="Pas encore de recommandation"
              body={
                profile
                  ? 'Aucune offre publiee ne correspond a votre secteur, vos zones ou vos types de partenariat pour le moment. Completez votre profil pour affiner les correspondances.'
                  : 'Completez le profil de votre entreprise (secteur, zones, types de partenariat) pour activer les recommandations.'
              }
              action={
                <Button asChild variant="outline">
                  <Link to="/mon-entreprise">Completer mon profil</Link>
                </Button>
              }
            />
          ) : (
            <EmptyState
              icon={<Store className="size-6" />}
              title="Aucune offre publiee"
              body="Aucune autre entreprise n'a publie d'offre ouverte pour le moment. Revenez plus tard."
            />
          )
        ) : (
          <div className="grid gap-4 xl:grid-cols-2">
            {shownOffers.map((offer) => (
              <MarketTeaserCard
                key={offer.offre_id}
                offer={offer}
                rfpDownloading={rfpDownloadId === offer.offre_id}
                onDownloadRfp={() => void handleDownloadRfpPdf(offer)}
              />
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  )
}

function MarketHubTile(props: {
  icon: LucideIcon
  label: string
  caption: string
  active: boolean
  onClick: () => void
}) {
  const Icon = props.icon
  return (
    <button
      type="button"
      onClick={props.onClick}
      className={cn(
        'flex items-center gap-3 rounded-xl border p-4 text-left transition-colors',
        props.active
          ? 'border-primary/50 bg-primary/[0.05] ring-primary/10 ring-2'
          : 'border-border bg-card hover:border-primary/40',
      )}
    >
      <div className="bg-primary/10 text-primary flex size-9 items-center justify-center rounded-lg">
        <Icon className="size-4" />
      </div>
      <div className="min-w-0">
        <p className="text-sm font-semibold">{props.label}</p>
        <p className="text-muted-foreground truncate text-xs">{props.caption}</p>
      </div>
    </button>
  )
}

function MarketTeaserCard(props: {
  offer: BusinessOffer
  rfpDownloading: boolean
  onDownloadRfp: () => void
}) {
  const { offer } = props
  const sector = cleanSector(offer.source_sector)
  const announcementPath = `/marche/offres/${encodeURIComponent(offer.offre_id)}`

  return (
    <article className="border-border bg-card flex h-full flex-col rounded-2xl border p-5 shadow-sm transition-shadow hover:shadow-md">
      {/* Identity row: owner enterprise + publication status */}
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <InitialsAvatar name={offer.requester_enterprise_name || offer.title} />
          <div className="min-w-0">
            <p className="text-muted-foreground text-[0.65rem] font-medium tracking-wide uppercase">
              Publiee par
            </p>
            <p className="truncate text-sm font-semibold">
              {offer.requester_enterprise_name || 'Entreprise proprietaire'}
            </p>
          </div>
        </div>
        <Badge variant="success">Publiee</Badge>
      </div>

      {/* Teaser: title + short public summary only (full text lives on the page) */}
      <h3 className="mt-4 text-lg font-semibold leading-snug">{offer.title}</h3>
      <p className="text-muted-foreground mt-1.5 line-clamp-2 text-sm leading-relaxed">
        {offer.summary || 'Resume public non disponible. Consultez l\'annonce complete.'}
      </p>

      {/* Key facts as chips - no long text blocks in the card */}
      <div className="mt-4 flex flex-wrap gap-1.5">
        {offer.partner_type ? (
          <SignalChip tone="accent" label={offer.partner_type} />
        ) : null}
        {offer.target_zone ? (
          <SignalChip icon={<MapPin />} label={offer.target_zone} />
        ) : null}
        {sector ? <SignalChip tone="muted" label={sector} /> : null}
        {offer.duration_text ? (
          <SignalChip icon={<Clock3 />} label={offer.duration_text} />
        ) : null}
        {offer.budget_text ? (
          <SignalChip icon={<Wallet />} label={offer.budget_text} />
        ) : null}
        {offer.submission_deadline ? (
          <SignalChip
            tone="warning"
            icon={<CalendarDays />}
            label={`Echeance ${offer.submission_deadline}`}
          />
        ) : null}
        {offer.has_public_rfp ? (
          <SignalChip tone="success" icon={<FileText />} label="RFP disponible" />
        ) : null}
      </div>

      {/* Compact RFP artifact row */}
      {offer.has_public_rfp ? (
        <div className="border-border bg-background/50 mt-4 flex items-center justify-between gap-2 rounded-xl border px-3 py-2">
          <p className="flex min-w-0 items-center gap-2 text-xs font-medium">
            <FileText className="text-success size-4 shrink-0" />
            <span className="truncate">Cahier RFP public attache</span>
          </p>
          <div className="flex shrink-0 gap-1.5">
            <Button asChild variant="ghost" size="sm">
              <Link to={announcementPath}>Voir RFP</Link>
            </Button>
            <Button
              size="sm"
              variant="ghost"
              disabled={props.rfpDownloading}
              onClick={props.onDownloadRfp}
            >
              <Download className="size-4" />
              {props.rfpDownloading ? '...' : 'PDF'}
            </Button>
          </div>
        </div>
      ) : null}

      {/* Action hierarchy: consult -> enterprise -> apply (primary) */}
      <div className="border-border mt-auto flex flex-wrap items-center gap-2 border-t pt-4">
        <Button asChild variant="outline" size="sm">
          <Link to={announcementPath}>
            <FileText className="size-4" />
            Voir l'annonce
          </Link>
        </Button>
        {offer.requester_enterprise_id ? (
          <Button asChild variant="outline" size="sm">
            <Link to={`/entreprise/${encodeURIComponent(offer.requester_enterprise_id)}`}>
              <Building2 className="size-4" />
              Entreprise
            </Link>
          </Button>
        ) : null}
        <Button asChild size="sm" className="ml-auto">
          <Link to={`${announcementPath}/postuler`}>
            Postuler
            <ArrowRight className="size-4" />
          </Link>
        </Button>
      </div>
    </article>
  )
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}
