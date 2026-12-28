import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  ArrowRight,
  Building2,
  CalendarDays,
  Download,
  FileText,
  Lock,
  MapPin,
  Target,
  Users,
} from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  DefinitionList,
  EmptyState,
  InitialsAvatar,
  PageHeader,
  SectionCard,
  SignalChip,
  StatusBadge,
} from '@/components/shared'
import { FastApiClient } from '@/lib/api'
import type { BusinessDocument, BusinessOffer } from '@/types/api'

import {
  buildOperationalNeed,
  buildPartnerProfile,
  buildPublicAnnouncementLead,
  cleanSector,
  valueOrDash,
} from './marketplace-shared'

export function MarketplaceOfferPage(props: { authToken: string | null }) {
  const { offreId = '' } = useParams()
  const client = useMemo(() => new FastApiClient(), [])
  const [offer, setOffer] = useState<BusinessOffer | null>(null)
  const [rfp, setRfp] = useState<BusinessDocument | null>(null)
  const [rfpPreviewUrl, setRfpPreviewUrl] = useState<string | null>(null)
  const [pending, setPending] = useState(true)
  const [rfpPending, setRfpPending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let revoked = false

    const load = async () => {
      if (!offreId) {
        setError('Offre introuvable.')
        setPending(false)
        return
      }

      setPending(true)
      setError(null)
      try {
        const nextOffer = await client.getMarketplaceOfferDetail(offreId, props.authToken)
        if (revoked) return
        setOffer(nextOffer)
        setPending(false)

        // The RFP artifact is decorative for the announcement itself: any
        // failure here degrades the PDF panel only, never the whole page.
        if (nextOffer.has_public_rfp) {
          setRfpPending(true)
          try {
            const nextRfp = await client.getMarketplaceOfferRfp(offreId, props.authToken)
            if (revoked) return
            setRfp(nextRfp)

            const { blob } = await client.downloadDocumentPdf(
              {
                doc_type: nextRfp.doc_type,
                document: nextRfp.document_text,
                metadata: nextRfp.metadata,
                context: nextRfp.context,
              },
              props.authToken,
            )
            if (revoked) return
            const nextUrl = URL.createObjectURL(blob)
            setRfpPreviewUrl((current) => {
              if (current) URL.revokeObjectURL(current)
              return nextUrl
            })
          } catch {
            if (!revoked) {
              setRfpPreviewUrl((current) => {
                if (current) URL.revokeObjectURL(current)
                return null
              })
            }
          }
        } else {
          setRfp(null)
          setRfpPreviewUrl((current) => {
            if (current) URL.revokeObjectURL(current)
            return null
          })
        }
      } catch (caught) {
        if (revoked) return
        setError(caught instanceof Error ? caught.message : 'Chargement impossible.')
        setOffer(null)
      } finally {
        if (!revoked) {
          setPending(false)
          setRfpPending(false)
        }
      }
    }

    void load()

    return () => {
      revoked = true
    }
  }, [client, offreId, props.authToken])

  useEffect(() => {
    return () => {
      if (rfpPreviewUrl) {
        URL.revokeObjectURL(rfpPreviewUrl)
      }
    }
  }, [rfpPreviewUrl])

  const handleDownloadRfpPdf = async () => {
    if (!rfp) return
    try {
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
        caught instanceof Error ? caught.message : 'Le telechargement du RFP a echoue.'
      toast.error(message)
    }
  }

  if (pending) {
    return (
      <SectionCard
        title="Annonce publique"
        subtitle="Chargement de l'offre et de ses artefacts publics."
      >
        <p className="text-muted-foreground text-sm">Chargement de l'offre...</p>
      </SectionCard>
    )
  }

  if (!offer) {
    return (
      <SectionCard title="Annonce publique" subtitle="Consultation d'une offre publiee.">
        <EmptyState
          icon={<FileText className="size-6" />}
          title="Offre introuvable"
          body={error ?? "Cette offre n'est plus accessible sur le marche."}
          action={
            <Button asChild variant="outline">
              <Link to="/marche">Retour au marche</Link>
            </Button>
          }
        />
      </SectionCard>
    )
  }

  const applyPath = `/marche/offres/${encodeURIComponent(offer.offre_id)}/postuler`
  const sector = cleanSector(offer.source_sector)
  const requiredDocuments = offer.rfp_required_documents ?? []

  return (
    <div className="space-y-5 pb-20">
      {/* Hero: enterprise, title, status, deadline, RFP badge */}
      <PageHeader
        eyebrow="Marche"
        title={offer.title}
        description={buildPublicAnnouncementLead(offer)}
        lead={<InitialsAvatar name={offer.requester_enterprise_name || offer.title} size="lg" />}
        aside={
          <>
            <StatusBadge tone="success">Offre publiee</StatusBadge>
            {offer.has_public_rfp ? <StatusBadge tone="accent">RFP joint</StatusBadge> : null}
          </>
        }
        highlights={[
          {
            label: 'Entreprise',
            value: offer.requester_enterprise_name || 'Entreprise proprietaire',
          },
          { label: 'Echeance', value: valueOrDash(offer.submission_deadline) },
          { label: 'Zone cible', value: valueOrDash(offer.target_zone) },
        ]}
      />

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,1.15fr)]">
        <div className="space-y-5">
          {/* Resume court de l'opportunite */}
          <SectionCard
            title="Resume de l'opportunite"
            subtitle="Version courte publiee sur le marche."
            actions={
              <div className="flex flex-wrap gap-2">
                {offer.requester_enterprise_id ? (
                  <Button asChild variant="outline" size="sm">
                    <Link
                      to={`/entreprise/${encodeURIComponent(offer.requester_enterprise_id)}`}
                    >
                      <Building2 className="size-4" />
                      Voir l'entreprise
                    </Link>
                  </Button>
                ) : null}
                <Button asChild size="sm">
                  <Link to={applyPath}>
                    Postuler
                    <ArrowRight className="size-4" />
                  </Link>
                </Button>
              </div>
            }
          >
            <p className="text-sm leading-relaxed">
              {offer.summary || 'Resume public non disponible.'}
            </p>
            <div className="mt-4 flex flex-wrap gap-1.5">
              {offer.partner_type ? (
                <SignalChip tone="accent" label={offer.partner_type} />
              ) : null}
              {offer.target_zone ? (
                <SignalChip icon={<MapPin />} label={offer.target_zone} />
              ) : null}
              {sector ? <SignalChip tone="muted" label={sector} /> : null}
              {offer.submission_deadline ? (
                <SignalChip
                  tone="warning"
                  icon={<CalendarDays />}
                  label={`Echeance ${offer.submission_deadline}`}
                />
              ) : null}
            </div>
          </SectionCard>

          {/* Besoin operationnel */}
          <SectionCard
            title="Besoin operationnel"
            subtitle="Ce que l'entreprise emettrice cherche a realiser."
          >
            <div className="flex items-start gap-3">
              <Target className="text-primary mt-0.5 size-4 shrink-0" />
              <p className="text-sm leading-relaxed">{buildOperationalNeed(offer)}</p>
            </div>
          </SectionCard>

          {/* Profil recherche */}
          <SectionCard
            title="Profil recherche"
            subtitle="Attentes publiees sur le partenaire candidat."
          >
            <div className="flex items-start gap-3">
              <Users className="text-primary mt-0.5 size-4 shrink-0" />
              <p className="text-sm leading-relaxed">{buildPartnerProfile(offer)}</p>
            </div>
            {offer.required_partner_certifications?.length ? (
              <div className="mt-4">
                <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
                  Certifications attendues
                </p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {offer.required_partner_certifications.map((certification) => (
                    <Badge key={certification} variant="secondary">
                      {certification}
                    </Badge>
                  ))}
                </div>
              </div>
            ) : null}
          </SectionCard>

          {/* Cadre de collaboration */}
          <SectionCard
            title="Cadre de collaboration"
            subtitle="Conditions publiques de l'engagement."
          >
            <DefinitionList
              items={[
                { label: 'Type de partenaire', value: valueOrDash(offer.partner_type) },
                { label: 'Zone cible', value: valueOrDash(offer.target_zone) },
                { label: 'Duree', value: valueOrDash(offer.duration_text) },
                { label: 'Budget', value: valueOrDash(offer.budget_text) },
                {
                  label: 'Echeance de soumission',
                  value: valueOrDash(offer.submission_deadline),
                },
              ]}
            />
          </SectionCard>

          {/* Confidentialite: bloc separe, jamais melange au cadrage */}
          {offer.confidentiality_text ? (
            <SectionCard
              title="Confidentialite"
              subtitle="Cadre de partage des informations sensibles."
            >
              <div className="border-border bg-background/50 flex items-start gap-3 rounded-xl border p-4">
                <Lock className="text-muted-foreground mt-0.5 size-4 shrink-0" />
                <p className="text-sm leading-relaxed">{offer.confidentiality_text}</p>
              </div>
            </SectionCard>
          ) : null}
        </div>

        {/* RFP public: artefact PDF, jamais texte brut */}
        <SectionCard
          title="RFP public"
          subtitle={
            offer.has_public_rfp
              ? "L'appel a candidatures officiel, publie comme artefact PDF."
              : "Aucun RFP public n'est attache a cette offre."
          }
          actions={
            offer.has_public_rfp && rfp ? (
              <Button size="sm" variant="outline" onClick={() => void handleDownloadRfpPdf()}>
                <Download className="size-4" />
                Telecharger le PDF
              </Button>
            ) : null
          }
        >
          {offer.has_public_rfp ? (
            <div className="space-y-4">
              {requiredDocuments.length ? (
                <div className="border-border bg-background/50 rounded-xl border p-4">
                  <p className="text-[0.7rem] font-medium tracking-wide uppercase">
                    Pieces attendues des candidats
                  </p>
                  <ul className="text-muted-foreground mt-2 grid gap-1 text-sm sm:grid-cols-2">
                    {requiredDocuments.map((piece) => (
                      <li key={piece} className="flex items-start gap-2">
                        <FileText className="mt-0.5 size-3.5 shrink-0" />
                        <span>{piece}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}

              {rfpPending ? (
                <p className="text-muted-foreground text-sm">Preparation de l'aperçu PDF...</p>
              ) : rfpPreviewUrl ? (
                <div className="border-border bg-background overflow-hidden rounded-2xl border">
                  <iframe
                    title={`RFP ${offer.title}`}
                    src={rfpPreviewUrl}
                    className="h-[720px] w-full"
                  />
                </div>
              ) : (
                <EmptyState
                  icon={<FileText className="size-6" />}
                  title="Apercu PDF indisponible"
                  body="Le RFP existe mais son apercu n'a pas pu etre charge pour le moment."
                />
              )}
            </div>
          ) : (
            <EmptyState
              icon={<FileText className="size-6" />}
              title="Pas de RFP public"
              body="Cette annonce reste consultable sans cahier RFP attache."
            />
          )}
        </SectionCard>
      </div>

      {/* CTA sticky: postuler reste accessible pendant toute la lecture */}
      <div className="fixed inset-x-0 bottom-4 z-40 flex justify-center px-4">
        <div className="border-border bg-card/95 flex items-center gap-3 rounded-full border py-2 pr-2 pl-5 shadow-lg backdrop-blur">
          <p className="text-muted-foreground hidden text-xs sm:block">
            {offer.submission_deadline
              ? `Candidatures ouvertes jusqu'au ${offer.submission_deadline}`
              : 'Candidatures ouvertes'}
          </p>
          <Button asChild size="sm" className="rounded-full">
            <Link to={applyPath}>
              Postuler a cette offre
              <ArrowRight className="size-4" />
            </Link>
          </Button>
        </div>
      </div>
    </div>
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
