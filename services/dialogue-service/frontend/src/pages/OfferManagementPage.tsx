import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  ArrowLeft,
  Building2,
  CalendarClock,
  CircleDollarSign,
  FileText,
  Inbox,
  MapPin,
  Megaphone,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Target,
  Timer,
  Users,
  WandSparkles,
} from 'lucide-react'

import { ChatWorkspace } from '@/components/ChatWorkspace'
import { PublicationAssist } from '@/components/PublicationAssist'
import {
  DefinitionList,
  EmptyState,
  OfferLifecycleBadge,
  SignalChip,
} from '@/components/shared'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { FastApiClient } from '@/lib/api'
import { cn } from '@/lib/utils'
import type { PlatformState } from '@/hooks/usePlatformState'
import type { BusinessOffer } from '@/types/api'

type MobilePane = 'conversation' | 'details'

const OPERATIONAL_ACTIONS = [
  {
    label: 'Modifier',
    prompt: "modifier l'offre",
    icon: WandSparkles,
  },
  {
    label: 'Lancer matching',
    prompt: 'lancer la recherche',
    icon: Target,
  },
  {
    label: 'Generer document',
    prompt: 'generer un document',
    icon: FileText,
  },
] as const

export function OfferManagementPage(props: {
  authToken: string | null
  accountName: string | null
  platform: PlatformState
}) {
  const { offreId = '' } = useParams()
  const navigate = useNavigate()
  const client = useMemo(() => new FastApiClient(), [])
  const [offer, setOffer] = useState<BusinessOffer | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [publicationMode, setPublicationMode] = useState(false)
  const [mobilePane, setMobilePane] = useState<MobilePane>('conversation')
  const [lastSyncedAt, setLastSyncedAt] = useState<Date | null>(null)

  const refreshOffer = useCallback(
    async (options?: { initial?: boolean }) => {
      if (!props.authToken || !offreId) return null
      if (options?.initial) setLoading(true)
      else setRefreshing(true)
      setError(null)
      try {
        const nextOffer = await client.getOfferDetail(offreId, props.authToken)
        setOffer(nextOffer)
        setLastSyncedAt(new Date())
        return nextOffer
      } catch (caught) {
        setError(
          caught instanceof Error
            ? caught.message
            : "Impossible de charger cette offre.",
        )
        return null
      } finally {
        setLoading(false)
        setRefreshing(false)
      }
    },
    [client, offreId, props.authToken],
  )

  useEffect(() => {
    props.platform.closeChat()
    void refreshOffer({ initial: true })
  }, [props.platform.closeChat, refreshOffer])

  useEffect(() => {
    if (
      offer &&
      (props.platform.operational.offreId !== offer.offre_id ||
        props.platform.operational.sessionId !== offer.session_id)
    ) {
      props.platform.bindOffer(offer)
    }
  }, [offer, props.platform.bindOffer, props.platform.operational.offreId, props.platform.operational.sessionId])

  const handleOperationalMessage = async (message: string) => {
    await props.platform.sendOperationalMessage(message)
    await refreshOffer()
  }

  const handlePublish = async (deadline: string | null) => {
    const published = await props.platform.publishCurrentOffer(offreId, deadline)
    if (published) await refreshOffer()
    return published
  }

  const handleGenerateRfp = async (fields: Record<string, unknown>) => {
    const generated = await props.platform.generateRfpFromPublication(fields)
    await refreshOffer()
    return generated
  }

  if (loading) {
    return (
      <div className="flex h-full items-center justify-center bg-background">
        <div className="text-muted-foreground flex items-center gap-2 text-sm">
          <RefreshCw className="size-4 animate-spin" />
          Ouverture de l'espace de gestion...
        </div>
      </div>
    )
  }

  if (!offer) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <EmptyState
          icon={<Inbox className="size-6" />}
          title="Offre indisponible"
          body={error ?? "Cette offre n'existe pas ou ne vous appartient pas."}
          action={
            <Button asChild variant="outline">
              <Link to="/mes-offres">Retour a mes offres</Link>
            </Button>
          }
        />
      </div>
    )
  }

  const isBound = props.platform.operational.offreId === offer.offre_id
  const priorities = extractPriorities(offer.review_summary)

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <header className="border-border bg-card/95 flex min-h-16 items-center justify-between gap-4 border-b px-4 py-3 backdrop-blur sm:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <Button asChild variant="ghost" size="icon" aria-label="Retour a mes offres">
            <Link to="/mes-offres">
              <ArrowLeft className="size-4" />
            </Link>
          </Button>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <p className="text-muted-foreground text-[0.68rem] font-semibold tracking-[0.16em] uppercase">
                Gestion de l'offre
              </p>
              <OfferLifecycleBadge
                publicationStatus={offer.publication_status}
                status={offer.status}
                state={offer.state}
              />
            </div>
            <h1 className="truncate text-base font-semibold sm:text-lg">{offer.title}</h1>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground hidden text-xs xl:inline">
            {lastSyncedAt
              ? `Synchronisee a ${lastSyncedAt.toLocaleTimeString('fr-FR', {
                  hour: '2-digit',
                  minute: '2-digit',
                })}`
              : 'Synchronisation en cours'}
          </span>
          <Button
            variant="outline"
            size="sm"
            disabled={refreshing}
            onClick={() => void refreshOffer()}
          >
            <RefreshCw className={cn('size-4', refreshing && 'animate-spin')} />
            <span className="hidden sm:inline">Actualiser</span>
          </Button>
        </div>
      </header>

      <div className="border-border bg-card flex gap-2 border-b p-2 lg:hidden">
        <Button
          className="flex-1"
          size="sm"
          variant={mobilePane === 'conversation' ? 'default' : 'ghost'}
          onClick={() => setMobilePane('conversation')}
        >
          Conversation
        </Button>
        <Button
          className="flex-1"
          size="sm"
          variant={mobilePane === 'details' ? 'default' : 'ghost'}
          onClick={() => setMobilePane('details')}
        >
          Details structures
        </Button>
      </div>

      <div className="grid min-h-0 flex-1 lg:grid-cols-[minmax(0,1.05fr)_minmax(27rem,0.95fr)]">
        <section
          className={cn(
            'min-h-0 border-r bg-card',
            mobilePane !== 'conversation' && 'hidden lg:block',
          )}
        >
          <div className="grid h-full min-h-0 grid-rows-[auto_minmax(0,1fr)]">
            <div className="border-border bg-background/65 border-b px-4 py-3 sm:px-5">
              <div className="flex flex-wrap items-center gap-2">
                {OPERATIONAL_ACTIONS.map((action) => {
                  const Icon = action.icon
                  return (
                    <Button
                      key={action.label}
                      size="sm"
                      variant="outline"
                      disabled={props.platform.ui.operationalPending || !isBound}
                      onClick={() => void handleOperationalMessage(action.prompt)}
                    >
                      <Icon className="size-4" />
                      {action.label}
                    </Button>
                  )
                })}
                {offer.publication_status === 'draft' ? (
                  <Button
                    size="sm"
                    disabled={!isBound}
                    onClick={() => setPublicationMode(true)}
                  >
                    <Megaphone className="size-4" />
                    Publier
                  </Button>
                ) : null}
              </div>
            </div>

            <div className="min-h-0">
              {publicationMode ? (
                <PublicationAssist
                  offreId={offer.offre_id}
                  offerLabel={offer.title}
                  ownerEmail={props.platform.auth.user?.email ?? ''}
                  onPublish={handlePublish}
                  onGenerateRfp={handleGenerateRfp}
                  onExit={() => setPublicationMode(false)}
                />
              ) : !isBound ? (
                <div className="flex h-full items-center justify-center p-6">
                  <div className="text-muted-foreground flex items-center gap-2 text-sm">
                    <RefreshCw className="size-4 animate-spin" />
                    Restauration de la conversation...
                  </div>
                </div>
              ) : (
                <ChatWorkspace
                  className="h-full min-h-0 rounded-none border-0 shadow-none"
                  panelTitle="Conversation operationnelle"
                  panelSubtitle={`Offre: ${offer.title}`}
                  messages={props.platform.operational.history}
                  pending={props.platform.ui.operationalPending}
                  error={props.platform.ui.operationalError}
                  placeholder="Modifiez l'offre ou declenchez une action..."
                  submitLabel="Mettre a jour"
                  onSubmit={handleOperationalMessage}
                />
              )}
            </div>
          </div>
        </section>

        <OfferLiveDetails
          className={mobilePane !== 'details' ? 'hidden lg:flex' : 'flex'}
          offer={offer}
          ownerName={offer.requester_enterprise_name || props.accountName || 'Entreprise proprietaire'}
          priorities={priorities}
          error={error}
          onMatching={() => {
            props.platform.bindOffer(offer)
            navigate('/matching')
          }}
          onDocuments={() => navigate('/documents')}
          onSubmissions={() =>
            navigate(`/soumissions?offre=${encodeURIComponent(offer.offre_id)}`)
          }
          onPublish={() => {
            setMobilePane('conversation')
            setPublicationMode(true)
          }}
        />
      </div>
    </div>
  )
}

function OfferLiveDetails(props: {
  offer: BusinessOffer
  ownerName: string
  priorities: string[]
  error: string | null
  className?: string
  onMatching: () => void
  onDocuments: () => void
  onSubmissions: () => void
  onPublish: () => void
}) {
  const { offer } = props
  return (
    <aside className={cn('min-h-0 flex-col bg-background', props.className)}>
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="space-y-5 p-4 sm:p-6">
          <section className="border-border bg-card rounded-2xl border p-5 shadow-xs">
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <p className="text-muted-foreground text-[0.68rem] font-semibold tracking-[0.16em] uppercase">
                  Offre structuree en temps reel
                </p>
                <h2 className="mt-2 text-xl font-semibold tracking-tight">{offer.title}</h2>
                <p className="text-muted-foreground mt-2 text-sm leading-relaxed">
                  {offer.summary || 'Le resume sera enrichi au fil de la conversation.'}
                </p>
              </div>
              <span className="bg-success/12 text-success mt-1 flex shrink-0 items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium">
                <span className="size-1.5 rounded-full bg-current" />
                A jour
              </span>
            </div>
          </section>

          {props.error ? (
            <p className="border-destructive/30 bg-destructive/10 text-destructive rounded-xl border px-4 py-3 text-sm">
              {props.error}
            </p>
          ) : null}

          <section className="border-border bg-card rounded-2xl border p-5">
            <SectionTitle icon={<Building2 />} title="Identite et cadrage" />
            <DefinitionList
              items={[
                { label: 'Entreprise proprietaire', value: props.ownerName },
                { label: 'Secteur', value: valueOrNotProvided(offer.source_sector) },
                { label: 'Type de partenaire', value: valueOrNotProvided(offer.partner_type) },
                { label: 'Zone cible', value: valueOrNotProvided(offer.target_zone) },
                { label: 'Budget', value: formatBudget(offer) },
                { label: 'Duree', value: valueOrNotProvided(offer.duration_text) },
              ]}
            />
          </section>

          <section className="border-border bg-card rounded-2xl border p-5">
            <SectionTitle icon={<ShieldCheck />} title="Exigences et conformite" />
            <div className="space-y-4">
              <TagGroup
                label="Certifications de l'entreprise"
                values={offer.company_certifications}
              />
              <TagGroup
                label="Certifications requises du partenaire"
                values={offer.required_partner_certifications}
              />
              <DefinitionList
                items={[
                  {
                    label: 'Confidentialite',
                    value: valueOrNotProvided(offer.confidentiality_text),
                  },
                  {
                    label: 'Exclusivite',
                    value: valueOrNotProvided(offer.exclusivity_text),
                  },
                ]}
              />
            </div>
          </section>

          <section className="border-primary/25 bg-primary/[0.035] rounded-2xl border p-5">
            <SectionTitle icon={<Sparkles />} title="Priorites ajoutees" />
            {props.priorities.length > 0 ? (
              <ul className="space-y-2">
                {props.priorities.map((priority) => (
                  <li key={priority} className="flex gap-2 text-sm leading-relaxed">
                    <span className="bg-primary mt-2 size-1.5 shrink-0 rounded-full" />
                    <span>{priority}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-muted-foreground text-sm">
                Aucune priorite specifique ajoutee pour le moment.
              </p>
            )}
          </section>

          <section className="grid grid-cols-3 gap-3">
            <LiveMetric
              icon={<Target />}
              label="Matching"
              value={offer.has_matching ? offer.matching_candidates_count ?? 'Oui' : 'Non'}
              active={offer.has_matching}
            />
            <LiveMetric
              icon={<FileText />}
              label="Documents"
              value={offer.documents_count ?? 0}
              active={(offer.documents_count ?? 0) > 0}
            />
            <LiveMetric
              icon={<Users />}
              label="Candidatures"
              value={offer.submissions_count ?? 0}
              active={(offer.submissions_count ?? 0) > 0}
            />
          </section>

          <section className="border-border bg-card rounded-2xl border p-5">
            <SectionTitle icon={<Timer />} title="Cycle de vie" />
            <div className="flex flex-wrap gap-2">
              <OfferLifecycleBadge
                publicationStatus={offer.publication_status}
                status={offer.status}
                state={offer.state}
              />
              {offer.submission_deadline ? (
                <SignalChip
                  tone="warning"
                  icon={<CalendarClock />}
                  label={`Echeance ${offer.submission_deadline}`}
                />
              ) : null}
              {offer.target_zone ? (
                <SignalChip icon={<MapPin />} label={offer.target_zone} />
              ) : null}
              {offer.budget_text ? (
                <SignalChip icon={<CircleDollarSign />} label={offer.budget_text} />
              ) : null}
            </div>
          </section>
        </div>
      </div>

      <div className="border-border bg-card grid grid-cols-2 gap-2 border-t p-3 sm:grid-cols-4">
        <Button size="sm" variant="outline" onClick={props.onMatching}>
          <Target className="size-4" />
          Matching
        </Button>
        <Button size="sm" variant="outline" onClick={props.onDocuments}>
          <FileText className="size-4" />
          Documents
        </Button>
        <Button size="sm" variant="outline" onClick={props.onSubmissions}>
          <Inbox className="size-4" />
          Candidatures
        </Button>
        {offer.publication_status === 'published' ? (
          <Button asChild size="sm">
            <Link to={`/marche/offres/${encodeURIComponent(offer.offre_id)}`}>
              Voir annonce
            </Link>
          </Button>
        ) : (
          <Button size="sm" onClick={props.onPublish}>
            <Megaphone className="size-4" />
            Publier
          </Button>
        )}
      </div>
    </aside>
  )
}

function SectionTitle(props: { icon: React.ReactNode; title: string }) {
  return (
    <h3 className="text-muted-foreground mb-4 flex items-center gap-2 text-[0.72rem] font-semibold tracking-[0.13em] uppercase [&_svg]:size-4">
      {props.icon}
      {props.title}
    </h3>
  )
}

function TagGroup(props: { label: string; values: string[] }) {
  return (
    <div className="space-y-2">
      <p className="text-muted-foreground text-[0.68rem] font-medium tracking-wide uppercase">
        {props.label}
      </p>
      {props.values.length > 0 ? (
        <div className="flex flex-wrap gap-1.5">
          {props.values.map((value) => (
            <Badge key={value} variant="secondary">
              {value}
            </Badge>
          ))}
        </div>
      ) : (
        <p className="text-muted-foreground text-sm">Non renseigne.</p>
      )}
    </div>
  )
}

function LiveMetric(props: {
  icon: React.ReactNode
  label: string
  value: string | number
  active: boolean
}) {
  return (
    <div className="border-border bg-card rounded-xl border p-3.5">
      <div
        className={cn(
          'flex size-8 items-center justify-center rounded-lg [&_svg]:size-4',
          props.active ? 'bg-success/12 text-success' : 'bg-muted text-muted-foreground',
        )}
      >
        {props.icon}
      </div>
      <p className="mt-3 font-mono text-lg font-semibold tabular-nums">{props.value}</p>
      <p className="text-muted-foreground mt-0.5 text-[0.65rem] font-medium tracking-wide uppercase">
        {props.label}
      </p>
    </div>
  )
}

function valueOrNotProvided(value: unknown): string {
  const normalized = String(value ?? '').trim()
  return normalized || 'Non renseigne'
}

function formatBudget(offer: BusinessOffer): string {
  if (offer.budget_text?.trim()) return offer.budget_text.trim()
  if (offer.budget_amount == null) return 'Non renseigne'
  return `${new Intl.NumberFormat('fr-MA').format(offer.budget_amount)} MAD`
}

function extractPriorities(reviewSummary?: string | null): string[] {
  const summary = String(reviewSummary ?? '').trim()
  if (!summary) return []
  const marker = /Priorit(?:e|es|\u00e9|\u00e9s) et attentes specifiques\s*:\s*/i
  const match = marker.exec(summary)
  if (!match) return []
  return summary
    .slice((match.index ?? 0) + match[0].length)
    .replace(/Vous pouvez maintenant[\s\S]*$/i, '')
    .split(/\r?\n/)
    .map((line) => line.replace(/^[-*\u2022\s]+/, '').trim())
    .filter(Boolean)
}
