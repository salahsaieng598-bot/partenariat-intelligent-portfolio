import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Building2,
  CalendarDays,
  ExternalLink,
  FilePlus2,
  FileText,
  Inbox,
  Layers,
  MessageSquare,
  Megaphone,
  Target,
} from 'lucide-react'

import {
  DefinitionList,
  EmptyState,
  MarkdownBlock,
  MetricStrip,
  OfferLifecycleBadge,
  PageHeader,
  SectionCard,
  SignalChip,
  resolveOfferLifecycle,
} from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { useBusinessWorkspace } from '@/hooks/useBusinessWorkspace'
import type { BusinessDocument, BusinessOffer } from '@/types/api'

type LoadDocuments = (offreId: string) => Promise<BusinessDocument[]>

const LIFECYCLE_STEPS = ['Brouillon', 'Prete', 'Publiee', 'Cloturee'] as const

type OpenOfferChat = (
  offer: BusinessOffer,
  options?: { publication?: boolean },
) => void
type OpenOfferMatching = (offer: BusinessOffer) => void
type ManageOffer = (offer: BusinessOffer) => void

function valueOrDash(value: unknown): string {
  if (value === null || value === undefined || value === '') return '-'
  return String(value)
}

const STATUS_FILTERS: { key: string; label: string; step: number | null }[] = [
  { key: 'tous', label: 'Toutes', step: null },
  { key: 'brouillon', label: 'Brouillons', step: 1 },
  { key: 'prete', label: 'Pretes', step: 2 },
  { key: 'publiee', label: 'Publiees', step: 3 },
  { key: 'cloturee', label: 'Cloturees', step: 4 },
]

export function OffersPage(props: {
  authToken: string | null
  onManageOffer: ManageOffer
  onOpenOfferChat: OpenOfferChat
  onOpenOfferMatching: OpenOfferMatching
  onStartNewOffer?: () => void
}) {
  const workspace = useBusinessWorkspace(props.authToken)
  const offers = workspace.offers
  const [detailOffer, setDetailOffer] = useState<BusinessOffer | null>(null)
  const [searchParams, setSearchParams] = useSearchParams()

  const activeFilter =
    STATUS_FILTERS.find((item) => item.key === (searchParams.get('statut') ?? 'tous')) ??
    STATUS_FILTERS[0]
  const visibleOffers =
    activeFilter.step === null
      ? offers
      : offers.filter(
          (offer) =>
            resolveOfferLifecycle({
              publicationStatus: offer.publication_status,
              status: offer.status,
              state: offer.state,
            }).step === activeFilter.step,
        )

  const publishedCount = offers.filter((o) => o.publication_status === 'published').length
  const receivedApplications = offers.reduce(
    (sum, offer) => sum + (offer.submissions_count ?? 0),
    0,
  )
  const documentsCount = offers.filter((o) => o.has_documents).length

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Mes offres"
        title="Pilotage de vos offres"
        description="L'offre est le centre de navigation : conversation, matching, candidatures, documents et publication s'ouvrent depuis chaque carte."
        aside={
          <div className="flex flex-wrap gap-2">
            <Button asChild variant="outline" size="sm">
              <Link to="/mon-entreprise">
                <Building2 className="size-4" />
                Mon entreprise
              </Link>
            </Button>
            {props.onStartNewOffer ? (
              <Button size="sm" onClick={props.onStartNewOffer}>
                <FilePlus2 className="size-4" />
                Deposer une offre
              </Button>
            ) : null}
          </div>
        }
      />

      <MetricStrip
        items={[
          { label: 'Offres', value: offers.length },
          { label: 'Publiees', value: publishedCount },
          { label: 'Candidatures recues', value: receivedApplications },
          { label: 'Avec documents', value: documentsCount },
        ]}
      />

      <SectionCard
        title="Registre des offres"
        subtitle="Filtrez par statut, puis pilotez chaque offre depuis sa carte."
        actions={
          <div className="flex flex-wrap gap-1.5">
            {STATUS_FILTERS.map((filter) => (
              <Button
                key={filter.key}
                size="sm"
                variant={filter.key === activeFilter.key ? 'default' : 'outline'}
                onClick={() =>
                  setSearchParams(filter.key === 'tous' ? {} : { statut: filter.key })
                }
              >
                {filter.label}
              </Button>
            ))}
          </div>
        }
      >
        {workspace.offersPending ? (
          <p className="text-muted-foreground text-sm">Chargement des offres...</p>
        ) : visibleOffers.length === 0 ? (
          <EmptyState
            icon={<Layers className="size-6" />}
            title={offers.length === 0 ? 'Aucune offre persistee' : 'Aucune offre pour ce filtre'}
            body="Commencez dans l'Assistant Offre pour structurer une offre, puis revenez ici pour la piloter jusqu'a la publication."
            action={
              props.onStartNewOffer ? (
                <Button onClick={props.onStartNewOffer}>
                  <FilePlus2 className="size-4" />
                  Deposer une offre
                </Button>
              ) : undefined
            }
          />
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            {visibleOffers.map((offer) => (
              <OfferCard
                key={offer.offre_id}
                offer={offer}
                onOpenDetail={setDetailOffer}
                onManageOffer={props.onManageOffer}
                onOpenOfferChat={props.onOpenOfferChat}
                onOpenOfferMatching={props.onOpenOfferMatching}
              />
            ))}
          </div>
        )}
      </SectionCard>

      <OfferDetailDialog
        offer={detailOffer}
        onClose={() => setDetailOffer(null)}
        onManageOffer={props.onManageOffer}
        onOpenOfferChat={props.onOpenOfferChat}
        onOpenOfferMatching={props.onOpenOfferMatching}
        loadDocuments={workspace.listDocuments}
      />
    </div>
  )
}

function OfferCard(props: {
  offer: BusinessOffer
  onOpenDetail: (offer: BusinessOffer) => void
  onManageOffer: ManageOffer
  onOpenOfferChat: OpenOfferChat
  onOpenOfferMatching: OpenOfferMatching
}) {
  const { offer } = props
  const lifecycle = resolveOfferLifecycle({
    publicationStatus: offer.publication_status,
    status: offer.status,
    state: offer.state,
  })
  const submissions = offer.submissions_count ?? 0

  return (
    <article
      role="button"
      tabIndex={0}
      onClick={() => props.onOpenDetail(offer)}
      onKeyDown={(event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          props.onOpenDetail(offer)
        }
      }}
      className="border-border bg-card hover:border-primary/40 focus-visible:ring-ring/40 flex h-full cursor-pointer flex-col rounded-xl border p-5 transition-colors focus:outline-none focus-visible:ring-2"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="line-clamp-1 text-[0.95rem] font-semibold">{offer.title}</h3>
          <p className="text-muted-foreground mt-1 line-clamp-2 text-sm leading-relaxed">
            {offer.summary || 'Resume non disponible.'}
          </p>
        </div>
        <OfferLifecycleBadge
          publicationStatus={offer.publication_status}
          status={offer.status}
          state={offer.state}
        />
      </div>

      {/* Lifecycle rail: draft -> ready -> published -> closed */}
      <div className="mt-4">
        <div className="flex items-center gap-1.5">
          {LIFECYCLE_STEPS.map((label, index) => {
            const reached = lifecycle.step >= index + 1
            return (
              <span
                key={label}
                title={label}
                className={`h-1.5 flex-1 rounded-full ${reached ? 'bg-primary' : 'bg-border'}`}
              />
            )
          })}
        </div>
        <div className="mt-2 flex items-center justify-between">
          <span className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
            {LIFECYCLE_STEPS[lifecycle.step - 1]}
          </span>
          <span className="text-muted-foreground text-[0.7rem] tabular-nums">
            Etape {lifecycle.step}/4
          </span>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap gap-2">
        <SignalChip
          tone={submissions > 0 ? 'accent' : 'muted'}
          icon={<Inbox />}
          label={`${submissions} candidature(s)`}
        />
        <SignalChip
          tone={offer.has_matching ? 'success' : 'muted'}
          icon={<Target />}
          label={offer.has_matching ? 'Matching' : 'Sans matching'}
        />
        <SignalChip
          tone={offer.has_documents ? 'success' : 'muted'}
          icon={<FileText />}
          label={`${offer.documents_count ?? 0} doc(s)`}
        />
        {offer.submission_deadline ? (
          <SignalChip
            tone="warning"
            icon={<CalendarDays />}
            label={`Echeance ${offer.submission_deadline}`}
          />
        ) : null}
      </div>

      <div className="border-border mt-auto flex flex-wrap gap-2 border-t pt-4">
        <Button
          size="sm"
          className="flex-1"
          onClick={(event) => {
            event.stopPropagation()
            props.onManageOffer(offer)
          }}
        >
          <MessageSquare className="size-4" />
          Gerer l'offre
        </Button>
        <Button
          size="sm"
          variant="outline"
          onClick={(event) => {
            event.stopPropagation()
            props.onOpenOfferMatching(offer)
          }}
        >
          <Target className="size-4" />
          Matching
        </Button>
        <Button
          size="sm"
          variant="outline"
          asChild
          onClick={(event) => event.stopPropagation()}
        >
          <Link to={`/soumissions?offre=${encodeURIComponent(offer.offre_id)}`}>
            <Inbox className="size-4" />
            Candidatures{(offer.submissions_count ?? 0) > 0 ? ` (${offer.submissions_count})` : ''}
          </Link>
        </Button>
        {offer.has_documents ? (
          <Button
            size="sm"
            variant="outline"
            onClick={(event) => {
              event.stopPropagation()
              props.onOpenDetail(offer)
            }}
          >
            <FileText className="size-4" />
            {offer.has_public_rfp ? 'Voir le RFP' : 'Voir document'}
          </Button>
        ) : null}
        {offer.publication_status === 'published' ? (
          <Button
            size="sm"
            variant="outline"
            asChild
            onClick={(event) => event.stopPropagation()}
          >
            <Link to={`/marche/offres/${encodeURIComponent(offer.offre_id)}`}>
              <ExternalLink className="size-4" />
              Annonce publique
            </Link>
          </Button>
        ) : null}
        {offer.publication_status === 'draft' ? (
          <Button
            size="sm"
            variant="outline"
            onClick={(event) => {
              event.stopPropagation()
              props.onOpenOfferChat(offer, { publication: true })
            }}
          >
            <Megaphone className="size-4" />
            Publier
          </Button>
        ) : null}
      </div>
    </article>
  )
}

function OfferDetailDialog(props: {
  offer: BusinessOffer | null
  onClose: () => void
  onManageOffer: ManageOffer
  onOpenOfferChat: OpenOfferChat
  onOpenOfferMatching: OpenOfferMatching
  loadDocuments: LoadDocuments
}) {
  const offer = props.offer
  const offreId = offer?.offre_id ?? null
  const [documents, setDocuments] = useState<BusinessDocument[]>([])
  const [documentsLoaded, setDocumentsLoaded] = useState(false)
  const [documentsPending, setDocumentsPending] = useState(false)

  // Reset the document panel whenever a different offer is opened.
  useEffect(() => {
    setDocuments([])
    setDocumentsLoaded(false)
    setDocumentsPending(false)
  }, [offreId])

  const handleLoadDocuments = async () => {
    if (!offreId) return
    setDocumentsPending(true)
    const result = await props.loadDocuments(offreId)
    setDocuments(result)
    setDocumentsLoaded(true)
    setDocumentsPending(false)
  }

  return (
    <Dialog open={Boolean(offer)} onOpenChange={(open) => (!open ? props.onClose() : undefined)}>
      <DialogContent className="max-h-[85vh] overflow-y-auto sm:max-w-2xl">
        {offer ? (
          <>
            <DialogHeader>
              <div className="flex items-start justify-between gap-3">
                <DialogTitle className="text-lg">{offer.title}</DialogTitle>
                <OfferLifecycleBadge
                  publicationStatus={offer.publication_status}
                  status={offer.status}
                  state={offer.state}
                />
              </div>
              <DialogDescription className="text-pretty">
                {offer.summary || 'Resume non disponible.'}
              </DialogDescription>
            </DialogHeader>

            <div className="space-y-5">
              <section>
                <h3 className="text-muted-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
                  Cadrage de l'offre
                </h3>
                <DefinitionList
                  items={[
                    { label: 'Secteur', value: valueOrDash(offer.source_sector) },
                    { label: 'Zone cible', value: valueOrDash(offer.target_zone) },
                    { label: 'Type de partenaire', value: valueOrDash(offer.partner_type) },
                    {
                      label: 'Exigence sectorielle partenaire',
                      value: valueOrDash(offer.partner_sector_requirement),
                    },
                    {
                      label: 'Taille de partenaire visee',
                      value: valueOrDash(offer.partner_size_preference),
                    },
                    { label: 'Duree', value: valueOrDash(offer.duration_text) },
                    { label: 'Budget', value: valueOrDash(offer.budget_text) },
                  ]}
                />
              </section>

              {(offer.company_certifications.length > 0 ||
                offer.required_partner_certifications.length > 0 ||
                offer.exclusivity_text ||
                offer.confidentiality_text) ? (
                <section>
                  <h3 className="text-muted-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
                    Contraintes et conformite
                  </h3>
                  <div className="space-y-3">
                    <CertCluster label="Certifications entreprise" items={offer.company_certifications} />
                    <CertCluster
                      label="Certifications requises du partenaire"
                      items={offer.required_partner_certifications}
                    />
                    {offer.exclusivity_text ? (
                      <p className="text-sm">
                        <span className="text-muted-foreground">Exclusivite : </span>
                        {offer.exclusivity_text}
                      </p>
                    ) : null}
                    {offer.confidentiality_text ? (
                      <p className="text-sm">
                        <span className="text-muted-foreground">Confidentialite : </span>
                        {offer.confidentiality_text}
                      </p>
                    ) : null}
                  </div>
                </section>
              ) : null}

              <section>
                <h3 className="text-muted-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
                  Cycle de vie
                </h3>
                <DefinitionList
                  items={[
                    { label: 'Publication', value: valueOrDash(offer.publication_status) },
                    { label: 'Echeance', value: valueOrDash(offer.submission_deadline) },
                    { label: 'Candidatures', value: offer.submissions_count ?? 0 },
                    { label: 'Documents', value: offer.documents_count ?? 0 },
                    { label: 'Matching', value: offer.has_matching ? 'Oui' : 'Non' },
                    { label: 'Derniere mise a jour', value: valueOrDash(offer.updated_at) },
                  ]}
                />
              </section>

              {offer.has_documents ? (
                <section>
                  <h3 className="text-muted-foreground mb-3 flex items-center gap-2 text-xs font-semibold tracking-wide uppercase">
                    <FileText className="size-3.5" />
                    Documents generes
                    {offer.has_public_rfp ? (
                      <Badge variant="success" className="normal-case">
                        RFP public
                      </Badge>
                    ) : null}
                  </h3>
                  {!documentsLoaded ? (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={documentsPending}
                      onClick={() => void handleLoadDocuments()}
                    >
                      <FileText className="size-4" />
                      {documentsPending
                        ? 'Chargement...'
                        : offer.has_public_rfp
                          ? 'Voir le RFP'
                          : 'Voir le document'}
                    </Button>
                  ) : documents.length === 0 ? (
                    <p className="text-muted-foreground text-sm">
                      Aucun document disponible pour cette offre.
                    </p>
                  ) : (
                    <div className="space-y-3">
                      {documents.map((doc) => (
                        <div
                          key={doc.document_id}
                          className="border-border bg-background/40 rounded-lg border p-3"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <p className="text-sm font-medium">
                              {doc.doc_type}
                              {doc.mode ? ` · ${doc.mode}` : ''}
                            </p>
                            {doc.status ? (
                              <Badge variant="secondary" className="normal-case">
                                {doc.status}
                              </Badge>
                            ) : null}
                          </div>
                          <div className="border-border mt-2 max-h-64 overflow-y-auto rounded-md border p-3">
                            <MarkdownBlock content={doc.document_text} />
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </section>
              ) : null}

              <div className="flex flex-wrap gap-2 border-t pt-4">
                <Button
                  size="sm"
                  onClick={() => {
                    props.onManageOffer(offer)
                    props.onClose()
                  }}
                >
                  <MessageSquare className="size-4" />
                  Gerer l'offre
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => props.onOpenOfferMatching(offer)}
                >
                  <Target className="size-4" />
                  Matching
                </Button>
                {offer.publication_status === 'draft' ? (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      props.onOpenOfferChat(offer, { publication: true })
                      props.onClose()
                    }}
                  >
                    <Megaphone className="size-4" />
                    Publier
                  </Button>
                ) : null}
              </div>
            </div>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  )
}

function CertCluster(props: { label: string; items: string[] }) {
  return (
    <div className="space-y-1.5">
      <p className="text-muted-foreground text-[0.7rem] font-medium tracking-wide uppercase">
        {props.label}
      </p>
      {props.items.length ? (
        <div className="flex flex-wrap gap-1.5">
          {props.items.map((item) => (
            <Badge key={item} variant="secondary">
              {item}
            </Badge>
          ))}
        </div>
      ) : (
        <p className="text-muted-foreground text-xs">Non renseigne.</p>
      )}
    </div>
  )
}
