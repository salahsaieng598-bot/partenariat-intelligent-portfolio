import {
  type ReactNode,
  useDeferredValue,
  useEffect,
  useMemo,
  useState,
} from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  BrainCircuit,
  Building2,
  CheckCircle2,
  ChevronDown,
  CircleDashed,
  Database,
  Filter,
  FlaskConical,
  Info,
  ListOrdered,
  Network,
  Search,
  Target,
  TrendingDown,
  TrendingUp,
} from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  DefinitionList,
  EmptyState,
  SectionCard,
} from '@/components/shared'
import { cn } from '@/lib/utils'
import type {
  BassShadowContribution,
  BassShadowResult,
  MatchingCandidate,
  MatchingResult,
} from '@/types/api'

export function MatchingWorkspace(props: {
  result: MatchingResult | null
  matchingPayload: Record<string, unknown> | null
}) {
  const [search, setSearch] = useState('')
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(
    null,
  )
  const deferredSearch = useDeferredValue(search)

  useEffect(() => {
    setSelectedCandidateId(props.result?.top_N[0]?.profil_id ?? null)
  }, [props.result])

  const filteredCandidates = useMemo(() => {
    if (!props.result) {
      return []
    }
    const needle = deferredSearch.trim().toLowerCase()
    if (!needle) {
      return props.result.top_N
    }
    return props.result.top_N.filter((candidate) => {
      const haystack = [candidate.org, candidate.profil_id, candidate.raison_c3]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
      return haystack.includes(needle)
    })
  }, [deferredSearch, props.result])

  const selectedCandidate =
    filteredCandidates.find(
      (candidate) => candidate.profil_id === selectedCandidateId,
    ) ?? filteredCandidates[0]

  if (!props.result && !props.matchingPayload) {
    return (
      <SectionCard
        title="Workspace matching"
        subtitle="Les resultats apparaitront ici, separes du transcript operationnel."
      >
        <EmptyState
          icon={<Target className="size-6" />}
          title="Aucun matching disponible"
          body="Lancez d'abord la recherche depuis l'Assistant Offre. Les candidats classes resteront ensuite consultables dans cet espace dedie."
        />
      </SectionCard>
    )
  }

  const matchingContext = extractMatchingContext(props.matchingPayload)

  if (!props.result) {
    return (
      <SectionCard
        title="Matching en attente"
        subtitle="Le backend a prepare la demande mais aucun classement final n'est encore disponible."
      >
        <div className="space-y-4">
          <EmptyState
            title="Pas encore de candidats classes"
            body="Le contexte de recherche a bien ete structure. Si le service Matching n'est pas disponible localement, cette vue reste votre point de reference dedie."
          />
          <ContextPanel title="Contexte transmis" context={matchingContext} />
        </div>
      </SectionCard>
    )
  }

  const c4Meta = readObject(props.result.metadata?.c4)
  const c4Used = c4Meta?.used === true
  const c4Status = c4Meta
    ? c4Used
      ? 'Actif'
      : 'Non utilise'
    : 'Non disponible'
  const bassMeta = readObject(props.result.metadata?.bass)
  const bassStatus = typeof bassMeta?.status === 'string' ? bassMeta.status : 'non_charge'
  const bassScored =
    typeof bassMeta?.candidates_scored === 'number'
      ? bassMeta.candidates_scored
      : props.result.top_N.filter((candidate) => candidate.bass_shadow).length
  const allCandidates = props.result.top_N

  return (
    <div className="space-y-5">
      <MatchingPipelineSummary
        c1Count={props.result.nb_candidats_c1}
        c2Count={props.result.nb_candidats_c2}
        eligibleCount={props.result.nb_apres_filtres_c3}
        finalCount={props.result.nb_final ?? props.result.top_N.length}
      />

      <div className="grid gap-3 lg:grid-cols-2">
        <ExperimentalLayerCard
          icon={<Network className="size-4" />}
          title="Signal relationnel C4"
          description={
            c4Used
              ? 'Le graphe apporte un signal relationnel complementaire au classement.'
              : 'Le graphe n\'est pas utilise pour ce run. Un score C4 a zero ne penalise pas le candidat.'
          }
          status={`C4 ${c4Status}`}
          tone={c4Used ? 'success' : 'muted'}
          detail={
            typeof c4Meta?.reason === 'string'
              ? c4Meta.reason
              : 'Le classement principal reste fonde sur C1, C2 et la validation C3.'
          }
        />
        <ExperimentalLayerCard
          icon={<FlaskConical className="size-4" />}
          title="Avis complementaire BASS"
          description="Estimation experte calculee apres le classement, sans modifier les rangs."
          status={formatBassStatus(bassStatus)}
          tone={bassStatus === 'scored' ? 'success' : 'warning'}
          detail={
            typeof bassMeta?.reason === 'string'
              ? bassMeta.reason
              : `${bassScored} candidat(s) analyses sur ${props.result.top_N.length}.`
          }
        />
      </div>

      <div className="border-primary/20 bg-primary/[0.035] flex gap-3 rounded-xl border px-4 py-3">
        <Info className="text-primary mt-0.5 size-4 shrink-0" />
        <p className="text-sm leading-relaxed">
          <span className="font-semibold">Comment lire cette page :</span>{' '}
          le classement RRF ordonne les candidats admissibles. BASS ajoute ensuite un
          avis expert independant. Un pourcentage BASS plus eleve ne change donc jamais
          la position du candidat.
        </p>
      </div>

      <div className="grid min-w-0 items-start gap-5 xl:grid-cols-[0.88fr_1.12fr] [&>*]:min-w-0">
        <SectionCard
          title="Candidats classes"
          subtitle="Le numero a gauche est le rang final. Pour C1 et C2, un rang plus petit est meilleur."
        >
          <div className="space-y-3">
            <div className="relative">
              <Search className="text-muted-foreground absolute top-1/2 left-3 size-4 -translate-y-1/2" />
              <Input
                className="pl-9"
                onChange={(event) => setSearch(event.target.value)}
                placeholder="Rechercher une entreprise..."
                value={search}
              />
            </div>
            <div className="space-y-2">
              {filteredCandidates.map((candidate) => {
                const isSelected =
                  candidate.profil_id === selectedCandidate?.profil_id
                const globalRank =
                  allCandidates.findIndex(
                    (item) => item.profil_id === candidate.profil_id,
                  ) + 1
                const bassProbability = readBassProbability(candidate.bass_shadow)
                return (
                  <button
                    key={candidate.profil_id}
                    type="button"
                    onClick={() => setSelectedCandidateId(candidate.profil_id)}
                    className={cn(
                      'relative w-full overflow-hidden rounded-xl border p-4 text-left transition-colors',
                      isSelected
                        ? 'border-primary bg-primary/[0.055] shadow-sm'
                        : 'border-border hover:border-primary/35 hover:bg-muted/30',
                    )}
                  >
                    {isSelected ? (
                      <span className="bg-primary absolute inset-y-0 left-0 w-1" />
                    ) : null}
                    <div className="flex items-start justify-between gap-3">
                      <div className="flex min-w-0 flex-1 items-start gap-3">
                        <span
                          className={cn(
                            'flex size-9 shrink-0 items-center justify-center rounded-lg border font-mono text-sm font-semibold',
                            isSelected
                              ? 'border-primary bg-primary text-primary-foreground'
                              : 'border-border bg-muted text-foreground',
                          )}
                        >
                          {globalRank}
                        </span>
                        <div className="min-w-0">
                          <p className="truncate text-sm font-semibold">
                            {candidate.org || `Candidat ${globalRank}`}
                          </p>
                          <p className="text-muted-foreground mt-1 text-xs">
                            Classement principal par fusion RRF
                          </p>
                        </div>
                      </div>
                      <Badge
                        variant={
                          candidate.passed_c3 === false ? 'warning' : 'success'
                        }
                      >
                        {candidate.passed_c3 === false
                          ? 'Non admissible'
                          : 'Admissible C3'}
                      </Badge>
                    </div>
                    <div className="mt-4 grid gap-2 sm:grid-cols-3">
                      <CandidateSignal
                        label="Semantique"
                        value={formatRankWithPrefix(candidate.rang_c1)}
                        detail={formatCosine(candidate.score_c1_cosinus)}
                      />
                      <CandidateSignal
                        label="Lexical"
                        value={formatRankWithPrefix(candidate.rang_c2)}
                        detail={formatBm25(candidate.score_c2_bm25)}
                      />
                      <CandidateSignal
                        accent
                        label="Avis BASS"
                        value={formatPercentage(bassProbability)}
                        detail={bassProbability === null ? 'Non disponible' : 'Hors classement'}
                      />
                    </div>
                    {isMeaningfulC3Reason(candidate.raison_c3) ? (
                      <p className="text-muted-foreground mt-2 text-xs leading-snug">
                        {candidate.raison_c3}
                      </p>
                    ) : null}
                  </button>
                )
              })}
              {filteredCandidates.length === 0 ? (
                <EmptyState
                  title="Aucun candidat trouve"
                  body="Modifiez votre recherche pour retrouver une entreprise du classement."
                />
              ) : null}
            </div>
          </div>
        </SectionCard>

        <SectionCard
          title="Pourquoi ce candidat est classe ici"
          subtitle="Lecture metier du classement principal, puis avis BASS clairement separe."
        >
          <div className="space-y-4">
            {selectedCandidate ? (
              <>
                <CandidateHeader
                  candidate={selectedCandidate}
                  rank={
                    allCandidates.findIndex(
                      (item) => item.profil_id === selectedCandidate.profil_id,
                    ) + 1
                  }
                />
                <MatchingSignalsPanel
                  candidate={selectedCandidate}
                  c4Used={c4Used}
                />
                {selectedCandidate.contributions ? (
                  <RrfContributionPanel
                    contributions={selectedCandidate.contributions}
                    score={selectedCandidate.rrf_score}
                  />
                ) : null}
                {selectedCandidate.profil_id ? (
                  <Button asChild variant="outline" size="sm" className="w-full">
                    <Link to={`/entreprise/${encodeURIComponent(selectedCandidate.profil_id)}`}>
                      <Building2 className="size-4" />
                      Voir la fiche entreprise
                    </Link>
                  </Button>
                ) : null}
                {selectedCandidate.c4_explanation ? (
                  <ContextPanel
                    title="Lecture C4"
                    body={formatC4Explanation(selectedCandidate.c4_explanation)}
                  />
                ) : null}
                {selectedCandidate.bass_shadow ? (
                  <BassShadowPanel result={selectedCandidate.bass_shadow} />
                ) : null}
                <TechnicalDetails candidate={selectedCandidate} c4Used={c4Used} />
              </>
            ) : (
              <EmptyState
                title="Aucun candidat selectionne"
                body="Choisissez une ligne dans le classement pour afficher son detail."
              />
            )}

            <details className="group border-border rounded-xl border">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-sm font-medium">
                Revoir le besoin transmis au moteur
                <ChevronDown className="text-muted-foreground size-4 transition-transform group-open:rotate-180" />
              </summary>
              <div className="border-t p-4">
                <ContextPanel title="Contexte du besoin" context={matchingContext} />
              </div>
            </details>
          </div>
        </SectionCard>
      </div>
    </div>
  )
}

function MatchingPipelineSummary(props: {
  c1Count?: number
  c2Count?: number
  eligibleCount?: number
  finalCount: number
}) {
  return (
    <section className="border-border bg-card rounded-xl border p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-sm font-semibold">Du besoin au classement final</p>
          <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
            C1 et C2 reperent des profils. C3 conserve uniquement les entreprises
            admissibles. RRF fusionne ensuite les deux rangs.
          </p>
        </div>
        <Badge variant="outline">RRF k = 60</Badge>
      </div>
      <div className="grid items-stretch gap-3 lg:grid-cols-[1.2fr_auto_1fr_auto_1fr]">
        <PipelineStage
          icon={<Search className="size-4" />}
          step="Etape 1"
          title="Reperage complementaire"
        >
          <div className="mt-3 grid grid-cols-2 gap-2">
            <PipelineCount
              label="C1 semantique"
              value={formatCount(props.c1Count)}
            />
            <PipelineCount
              label="C2 lexical"
              value={formatCount(props.c2Count)}
            />
          </div>
        </PipelineStage>
        <PipelineArrow />
        <PipelineStage
          icon={<Filter className="size-4" />}
          step="Etape 2"
          title="Eligibilite metier"
        >
          <p className="mt-3 font-mono text-2xl font-semibold tabular-nums">
            {formatCount(props.eligibleCount)}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            profils valides apres C3
          </p>
        </PipelineStage>
        <PipelineArrow />
        <PipelineStage
          icon={<ListOrdered className="size-4" />}
          step="Etape 3"
          title="Classement RRF"
        >
          <p className="mt-3 font-mono text-2xl font-semibold tabular-nums">
            {props.finalCount}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            candidats presentes pour revue
          </p>
        </PipelineStage>
      </div>
    </section>
  )
}

function PipelineStage(props: {
  icon: ReactNode
  step: string
  title: string
  children: ReactNode
}) {
  return (
    <div className="border-border bg-background/45 rounded-xl border p-4">
      <div className="flex items-center gap-2">
        <span className="text-primary bg-primary/10 flex size-8 items-center justify-center rounded-lg">
          {props.icon}
        </span>
        <div>
          <p className="text-muted-foreground text-[0.65rem] font-semibold tracking-wider uppercase">
            {props.step}
          </p>
          <p className="text-sm font-semibold">{props.title}</p>
        </div>
      </div>
      {props.children}
    </div>
  )
}

function PipelineCount(props: { label: string; value: string }) {
  return (
    <div className="bg-muted/70 rounded-lg px-3 py-2">
      <p className="font-mono text-lg font-semibold tabular-nums">{props.value}</p>
      <p className="text-muted-foreground text-[11px]">{props.label}</p>
    </div>
  )
}

function PipelineArrow() {
  return (
    <div className="text-muted-foreground hidden items-center justify-center lg:flex">
      <ArrowRight className="size-4" />
    </div>
  )
}

function ExperimentalLayerCard(props: {
  icon: ReactNode
  title: string
  description: string
  status: string
  tone: 'success' | 'warning' | 'muted'
  detail: string
}) {
  return (
    <div className="border-border bg-card rounded-xl border p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="flex min-w-0 items-start gap-3">
          <span className="bg-muted text-muted-foreground flex size-9 shrink-0 items-center justify-center rounded-lg">
            {props.icon}
          </span>
          <div className="min-w-0">
            <p className="text-sm font-semibold">{props.title}</p>
            <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
              {props.description}
            </p>
          </div>
        </div>
        <Badge variant={props.tone}>{props.status}</Badge>
      </div>
      <p className="text-muted-foreground mt-3 border-t pt-3 text-xs leading-relaxed">
        {props.detail}
      </p>
    </div>
  )
}

function CandidateSignal(props: {
  label: string
  value: string
  detail: string
  accent?: boolean
}) {
  return (
    <div
      className={cn(
        'rounded-lg border px-2.5 py-2',
        props.accent
          ? 'border-sky-200 bg-sky-50/70 dark:border-sky-900 dark:bg-sky-950/20'
          : 'border-border bg-background/65',
      )}
    >
      <p className="text-muted-foreground truncate text-[10px] font-semibold tracking-wide uppercase">
        {props.label}
      </p>
      <p className="mt-1 font-mono text-sm font-semibold tabular-nums">
        {props.value}
      </p>
      <p className="text-muted-foreground mt-0.5 truncate text-[10px]">
        {props.detail}
      </p>
    </div>
  )
}

function CandidateHeader(props: {
  candidate: MatchingCandidate
  rank: number
}) {
  return (
    <div className="border-border bg-background/50 flex flex-wrap items-center justify-between gap-4 rounded-xl border p-4">
      <div className="flex min-w-0 items-center gap-3">
        <span className="bg-primary text-primary-foreground flex size-11 shrink-0 items-center justify-center rounded-xl font-mono text-base font-semibold">
          #{props.rank}
        </span>
        <div className="min-w-0">
          <p className="truncate text-base font-semibold">
            {props.candidate.org || 'Entreprise candidate'}
          </p>
          <p className="text-muted-foreground mt-1 text-xs">
            Position issue du classement principal RRF
          </p>
        </div>
      </div>
      <div className="text-right">
        <p className="font-mono text-lg font-semibold tabular-nums">
          {formatScore(props.candidate.rrf_score)}
        </p>
        <p className="text-muted-foreground text-[11px]">
          score de fusion, pas un pourcentage
        </p>
      </div>
    </div>
  )
}

function MatchingSignalsPanel(props: {
  candidate: MatchingCandidate
  c4Used: boolean
}) {
  return (
    <div>
      <p className="text-muted-foreground mb-2 text-xs font-semibold tracking-wide uppercase">
        Signaux du classement principal
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        <MatchingSignalCard
          icon={<BrainCircuit className="size-4" />}
          title="C1 · Similarite semantique"
          value={formatRankWithPrefix(props.candidate.rang_c1)}
          detail={`${formatCosine(props.candidate.score_c1_cosinus)} entre l'offre et le profil`}
        />
        <MatchingSignalCard
          icon={<Database className="size-4" />}
          title="C2 · Correspondance lexicale"
          value={formatRankWithPrefix(props.candidate.rang_c2)}
          detail={`${formatBm25(props.candidate.score_c2_bm25)} sur les termes metier`}
        />
        <MatchingSignalCard
          icon={<CheckCircle2 className="size-4" />}
          title="C3 · Eligibilite metier"
          value={props.candidate.passed_c3 === false ? 'Bloque' : 'Valide'}
          detail={formatC3Reason(props.candidate.raison_c3)}
          tone={props.candidate.passed_c3 === false ? 'warning' : 'success'}
        />
        <MatchingSignalCard
          icon={<Network className="size-4" />}
          title="C4 · Signal relationnel"
          value={
            props.c4Used
              ? formatRankWithPrefix(props.candidate.rang_c4)
              : 'Non utilise'
          }
          detail={
            props.c4Used
              ? `Score relationnel ${formatScore(props.candidate.score_c4)}`
              : 'Le zero affiche dans les donnees brutes ne constitue pas une penalite.'
          }
          tone={props.c4Used ? 'default' : 'muted'}
        />
      </div>
    </div>
  )
}

function MatchingSignalCard(props: {
  icon: ReactNode
  title: string
  value: string
  detail: string
  tone?: 'default' | 'success' | 'warning' | 'muted'
}) {
  const tone = props.tone ?? 'default'
  return (
    <div
      className={cn(
        'rounded-xl border p-3',
        tone === 'success' && 'border-success/25 bg-success/[0.055]',
        tone === 'warning' && 'border-warning/25 bg-warning/[0.055]',
        tone === 'muted' && 'border-border bg-muted/35',
        tone === 'default' && 'border-border bg-background/45',
      )}
    >
      <div className="text-muted-foreground flex items-center gap-2 text-xs font-medium">
        {props.icon}
        {props.title}
      </div>
      <p className="mt-2 font-mono text-base font-semibold tabular-nums">
        {props.value}
      </p>
      <p className="text-muted-foreground mt-1 text-[11px] leading-relaxed">
        {props.detail}
      </p>
    </div>
  )
}

function RrfContributionPanel(props: {
  contributions: Record<string, number>
  score?: number
}) {
  const rows = [
    { key: 'c1', label: 'C1 semantique', color: 'bg-primary' },
    { key: 'c2', label: 'C2 lexical', color: 'bg-blue-500' },
    { key: 'c4', label: 'C4 relationnel', color: 'bg-amber-500' },
  ].filter((row) => (props.contributions[row.key] ?? 0) > 0)
  const total = rows.reduce(
    (sum, row) => sum + (props.contributions[row.key] ?? 0),
    0,
  )

  return (
    <div className="border-border rounded-xl border p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <p className="text-sm font-semibold">Construction du score RRF</p>
          <p className="text-muted-foreground mt-1 text-xs">
            Chaque moteur contribue selon son rang : plus le rang est proche de 1,
            plus sa contribution est forte.
          </p>
        </div>
        <Badge variant="outline" className="font-mono">
          total {formatScore(props.score)}
        </Badge>
      </div>
      <div className="mt-4 space-y-3">
        {rows.map((row) => {
          const value = props.contributions[row.key] ?? 0
          const share = total > 0 ? (value / total) * 100 : 0
          return (
            <div key={row.key}>
              <div className="mb-1.5 flex items-center justify-between gap-3 text-xs">
                <span>{row.label}</span>
                <span className="font-mono tabular-nums">
                  {formatScore(value)} · {share.toFixed(0)}%
                </span>
              </div>
              <div className="bg-muted h-1.5 overflow-hidden rounded-full">
                <div
                  className={cn('h-full rounded-full', row.color)}
                  style={{ width: `${Math.min(100, Math.max(0, share))}%` }}
                />
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function TechnicalDetails(props: {
  candidate: MatchingCandidate
  c4Used: boolean
}) {
  return (
    <details className="group border-border rounded-xl border">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-sm font-medium">
        Details techniques du resultat
        <ChevronDown className="text-muted-foreground size-4 transition-transform group-open:rotate-180" />
      </summary>
      <div className="border-t p-4">
        <DefinitionList
          items={[
            {
              label: 'Identifiant profil',
              value: (
                <span className="font-mono text-xs">{props.candidate.profil_id}</span>
              ),
            },
            { label: 'Score RRF brut', value: formatScore(props.candidate.rrf_score) },
            { label: 'Rang C1', value: formatRank(props.candidate.rang_c1) },
            { label: 'Cosinus C1', value: formatScore(props.candidate.score_c1_cosinus) },
            { label: 'Rang C2', value: formatRank(props.candidate.rang_c2) },
            { label: 'BM25 C2', value: formatScore(props.candidate.score_c2_bm25) },
            {
              label: 'Rang C4',
              value: props.c4Used ? formatRank(props.candidate.rang_c4) : 'Non utilise',
            },
            {
              label: 'Score C4',
              value: props.c4Used ? formatScore(props.candidate.score_c4) : 'Non utilise',
            },
          ]}
        />
      </div>
    </details>
  )
}

function BassShadowPanel(props: { result: BassShadowResult }) {
  const probability = readBassProbability(props.result)
  const observedCount = props.result.feature_vector?.observed_count
  const applicableCount = props.result.feature_vector?.applicable_count ?? 7
  const notApplicable = props.result.feature_vector?.not_applicable_variables ?? []
  const notApplicableSet = new Set(notApplicable)
  const marginalized = (
    props.result.inference?.marginalized_variables ??
    props.result.feature_vector?.unknown_variables ??
    []
  ).filter((variable) => !notApplicableSet.has(variable))
  const contributions = [...(props.result.inference?.contributions ?? [])]
    .sort(
      (first, second) =>
        Math.abs(second.leave_one_out_probability_delta) -
        Math.abs(first.leave_one_out_probability_delta),
    )
    .slice(0, 3)

  const coverage = typeof observedCount === 'number' ? observedCount : 0
  const coverageDenominator = Math.max(1, applicableCount)
  const coveragePercent = Math.min(
    100,
    Math.max(0, (coverage / coverageDenominator) * 100),
  )

  return (
    <div className="overflow-hidden rounded-xl border border-sky-200 dark:border-sky-900">
      <div className="bg-sky-50/75 p-4 dark:bg-sky-950/25">
        <div className="grid items-start gap-4 sm:grid-cols-[1fr_auto]">
          <div className="min-w-0 max-w-md">
            <div className="flex items-center gap-2">
              <span className="bg-sky-100 text-sky-700 flex size-8 items-center justify-center rounded-lg dark:bg-sky-900/60 dark:text-sky-200">
                <FlaskConical className="size-4" />
              </span>
              <div>
                <h3 className="text-sm font-semibold">Avis expert BASS</h3>
                <p className="text-muted-foreground text-[11px]">
                  Analyse complementaire en mode d'observation
                </p>
              </div>
            </div>
            <p className="text-muted-foreground mt-3 text-xs leading-relaxed">
              Ce pourcentage resume un modele bayesien configure par des parametres
              experts. Il ne represente ni une probabilite calibree de reussite, ni une
              recommandation d'accepter ce partenaire.
            </p>
          </div>
          <div className="w-full rounded-xl border border-sky-200 bg-white/80 px-4 py-3 text-center sm:min-w-40 sm:w-auto sm:text-right dark:border-sky-900 dark:bg-sky-950/40">
            <p className="text-muted-foreground text-[10px] font-semibold tracking-wide uppercase">
              Estimation de compatibilite
            </p>
            <p className="font-mono text-3xl font-semibold tabular-nums text-sky-800 dark:text-sky-200">
              {formatPercentage(probability)}
            </p>
            <p className="text-muted-foreground mt-1 text-[10px]">hors classement RRF</p>
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-sky-200 bg-white/65 p-3 dark:border-sky-900 dark:bg-sky-950/25">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium">Couverture des informations</span>
            <span className="font-mono font-semibold tabular-nums">
              {typeof observedCount === 'number'
                ? `${observedCount}/${applicableCount}`
                : '-'}{' '}
              · {formatCoverageLabel(coverage, applicableCount)}
            </span>
          </div>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-sky-100 dark:bg-sky-950">
            <div
              className="h-full rounded-full bg-sky-600"
              style={{ width: `${coveragePercent}%` }}
            />
          </div>
          <p className="text-muted-foreground mt-2 text-[11px] leading-relaxed">
            {marginalized.length} variable(s) absente(s) sont integrees comme incertitude,
            jamais transformees automatiquement en niveau faible.
          </p>
          {notApplicable.length ? (
            <p className="text-muted-foreground mt-1 text-[11px] leading-relaxed">
              {notApplicable.length} critere(s) ne s'appliquent pas a cette offre et sont
              exclus du taux de couverture.
            </p>
          ) : null}
        </div>
      </div>

      {contributions.length ? (
        <div className="border-t p-4">
          <p className="text-sm font-semibold">Ce qui fait varier l'estimation</p>
          <p className="text-muted-foreground mt-1 text-xs leading-relaxed">
            Les points indiquent l'effet local de chaque information observee lorsque les
            autres variables restent marginalisees.
          </p>
          <div className="mt-3 grid gap-2">
            {contributions.map((contribution) => (
              <div
                key={contribution.variable}
                className={cn(
                  'flex items-center justify-between gap-3 rounded-xl border px-3 py-3',
                  contribution.leave_one_out_probability_delta > 0
                    ? 'border-success/20 bg-success/[0.045]'
                    : contribution.leave_one_out_probability_delta < 0
                      ? 'border-warning/20 bg-warning/[0.045]'
                      : 'border-border bg-muted/30',
                )}
              >
                <div className="flex min-w-0 items-start gap-3">
                  <span
                    className={cn(
                      'mt-0.5 flex size-7 shrink-0 items-center justify-center rounded-lg',
                      contribution.leave_one_out_probability_delta > 0
                        ? 'bg-success/10 text-success'
                        : contribution.leave_one_out_probability_delta < 0
                          ? 'bg-warning/10 text-warning'
                          : 'bg-muted text-muted-foreground',
                    )}
                  >
                    {contribution.leave_one_out_probability_delta > 0 ? (
                      <TrendingUp className="size-4" />
                    ) : contribution.leave_one_out_probability_delta < 0 ? (
                      <TrendingDown className="size-4" />
                    ) : (
                      <CircleDashed className="size-4" />
                    )}
                  </span>
                  <div className="min-w-0">
                    <p className="text-xs font-semibold">
                    {formatBassVariable(contribution.variable)}
                    </p>
                    <p className="text-muted-foreground mt-0.5 text-[11px]">
                      Niveau observe : {formatBassLevel(contribution.level)} ·{' '}
                      {formatContributionEffect(contribution)}
                    </p>
                  </div>
                </div>
                <span
                  className={cn(
                    'shrink-0 font-mono text-sm font-semibold tabular-nums',
                    contribution.leave_one_out_probability_delta > 0
                      ? 'text-success'
                      : contribution.leave_one_out_probability_delta < 0
                        ? 'text-warning'
                        : 'text-muted-foreground',
                  )}
                >
                  {formatSignedPoints(contribution)}
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {marginalized.length ? (
        <div className="border-t p-4">
          <p className="text-sm font-semibold">Informations encore manquantes</p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {marginalized.map((variable) => (
              <Badge key={variable} variant="muted">
                {formatBassVariable(variable)}
              </Badge>
            ))}
          </div>
          <p className="text-muted-foreground mt-2 text-xs leading-relaxed">
            Completer ces donnees permettra une lecture plus individualisee du candidat.
          </p>
        </div>
      ) : null}

      {notApplicable.length ? (
        <div className="border-t p-4">
          <p className="text-sm font-semibold">Criteres non applicables</p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {notApplicable.map((variable) => (
              <Badge key={variable} variant="outline">
                {formatBassVariable(variable)}
              </Badge>
            ))}
          </div>
          <p className="text-muted-foreground mt-2 text-xs leading-relaxed">
            Exemple : aucune certification exigee ne constitue ni un avantage ni une
            penalite pour le candidat.
          </p>
        </div>
      ) : null}

      <div className="border-t bg-sky-50/55 px-4 py-3 dark:bg-sky-950/20">
        <div className="flex gap-2 text-xs leading-relaxed text-sky-950 dark:text-sky-100">
          <Info className="mt-0.5 size-4 shrink-0" />
          <p>
            <span className="font-semibold">Decision humaine obligatoire.</span>{' '}
            BASS ne modifie ni le score RRF, ni le rang, ni le statut du candidat.
          </p>
        </div>
      </div>

      <details className="group border-t">
        <summary className="text-muted-foreground flex cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-xs font-medium">
          Informations techniques BASS
          <ChevronDown className="size-4 transition-transform group-open:rotate-180" />
        </summary>
        <div className="border-t px-4 py-3">
          <DefinitionList
            items={[
              {
                label: 'Modele',
                value: props.result.inference?.model_version || '-',
              },
              {
                label: 'Type de partenariat',
                value:
                  props.result.inference?.metadata?.partnership_model_label ||
                  props.result.inference?.partnership_model ||
                  '-',
              },
              {
                label: 'Source des parametres',
                value: formatBassParameterSource(
                  props.result.inference?.metadata?.partnership_parameter_source,
                ),
              },
              {
                label: 'Calibration',
                value: props.result.inference?.calibrated ? 'Calibree' : 'Non calibree',
              },
              {
                label: 'Impact classement',
                value: props.result.ranking_affected ? 'Oui' : 'Aucun',
              },
            ]}
          />
          {props.result.inference?.warnings?.length ? (
            <p className="text-warning mt-3 text-xs">
              {props.result.inference.warnings.map(formatBassWarning).join(' · ')}
            </p>
          ) : null}
        </div>
      </details>
    </div>
  )
}

interface MatchingContext {
  secteur: string
  zone: string
  partenaire: string
  certif: string
}

function ContextPanel(props: {
  title: string
  context?: MatchingContext
  body?: string
}) {
  return (
    <div className="border-border bg-background/40 rounded-lg border p-4">
      <h3 className="text-muted-foreground mb-3 text-xs font-semibold tracking-wide uppercase">
        {props.title}
      </h3>
      {props.body ? (
        <p className="text-sm leading-relaxed">{props.body}</p>
      ) : null}
      {props.context ? (
        <DefinitionList
          items={[
            { label: 'Secteur', value: props.context.secteur || '-' },
            { label: 'Zone', value: props.context.zone || '-' },
            { label: 'Partenaire', value: props.context.partenaire || '-' },
            { label: 'Certifications', value: props.context.certif || '-' },
          ]}
        />
      ) : null}
    </div>
  )
}

function extractMatchingContext(
  payload: Record<string, unknown> | null,
): MatchingContext {
  const entities =
    payload && typeof payload.entites === 'object' && payload.entites
      ? (payload.entites as Record<string, Array<{ valeur?: string }>>)
      : {}

  return {
    secteur: extractEntityValues(entities.secteur),
    zone: extractEntityValues(entities.zone),
    partenaire: extractEntityValues(entities.partenaire),
    certif: extractCertificationValues(entities.certif),
  }
}

function extractEntityValues(values?: Array<{ valeur?: string }>): string {
  return (values ?? [])
    .map((entity) => entity.valeur)
    .filter(Boolean)
    .join(', ')
}

function extractCertificationValues(
  values?: Array<{ valeur?: string }>,
): string {
  const cleaned = (values ?? [])
    .map((entity) => entity.valeur?.trim() ?? '')
    .map((value) => value.split(/confidentialit[eé]\s*:/i, 1)[0].trim())
    .map((value) => value.replace(/[.,;:\s]+$/g, ''))
    .filter(Boolean)
    .map((value) =>
      /^aucune\b/i.test(value) ? 'Aucune certification requise' : value,
    )
  return [...new Set(cleaned)].join(', ')
}

function formatScore(value: number | undefined): string {
  return typeof value === 'number' ? value.toFixed(4) : '-'
}

function formatCount(value: number | undefined): string {
  return typeof value === 'number' ? String(value) : '-'
}

function formatRank(value: number | undefined): string {
  return typeof value === 'number' ? String(value) : '-'
}

function formatRankWithPrefix(value: number | undefined): string {
  return typeof value === 'number' && value > 0 ? `Rang #${value}` : 'Non repere'
}

function formatCosine(value: number | undefined): string {
  return typeof value === 'number'
    ? `${(Math.max(0, Math.min(1, value)) * 100).toFixed(1)}% similaire`
    : 'Similarite indisponible'
}

function formatBm25(value: number | undefined): string {
  return typeof value === 'number'
    ? `BM25 ${value.toFixed(2)}`
    : 'Score lexical indisponible'
}

function formatC3Reason(reason: string | undefined): string {
  if (!reason || reason.trim().toLowerCase() === 'ok') {
    return 'Les contraintes metier disponibles sont respectees.'
  }
  return reason
}

function isMeaningfulC3Reason(reason: string | undefined): boolean {
  return Boolean(reason && reason.trim().toLowerCase() !== 'ok')
}

function readObject(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function formatC4Explanation(explanation: {
  graph_support?: number
  priority_matches?: string[]
}): string {
  const parts = [`support graphe ${explanation.graph_support ?? 0}`]
  if (explanation.priority_matches?.length) {
    parts.push(`priorites couvertes: ${explanation.priority_matches.join(', ')}`)
  }
  return parts.join(' · ')
}

function readBassProbability(result?: BassShadowResult): number | null {
  const value = result?.inference?.expert_fit_probability
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function formatPercentage(value: number | null): string {
  return value === null ? '-' : `${(value * 100).toFixed(1)}%`
}

function formatBassStatus(status: string): string {
  const labels: Record<string, string> = {
    scored: 'BASS calcule',
    partial: 'BASS partiel',
    unavailable: 'BASS indisponible',
    disabled: 'BASS desactive',
    pending: 'BASS en attente',
    non_charge: 'BASS non charge',
  }
  return labels[status] ?? status
}

function formatBassWarning(warning: string): string {
  const labels: Record<string, string> = {
    'Expert prior only: no real outcome-labelled calibration dataset is available.':
      "Parametres experts uniquement : aucun jeu de donnees reel avec resultats observes n'est disponible pour la calibration.",
    'This shadow result must not change matching ranks or automate a decision.':
      "Ce resultat en mode d'observation ne doit modifier ni les rangs, ni automatiser une decision.",
    'Contributions are local sensitivities, not SHAP values.':
      'Les contributions affichees sont des sensibilites locales, pas des valeurs SHAP.',
  }
  return labels[warning] ?? warning
}

function formatBassParameterSource(value?: string): string {
  if (!value) return '-'
  if (value.includes('not_empirically_calibrated')) {
    return 'Hypotheses expertes versionnees, non calibrees'
  }
  return value
}

function formatBassVariable(variable: string): string {
  const labels: Record<string, string> = {
    X1_sector_compatibility: 'Compatibilite sectorielle',
    X2_certification_coverage: 'Couverture des certifications',
    X3_size_balance: 'Equilibre des tailles',
    X4_geographic_proximity: 'Proximite geographique',
    X5_verified_history: 'Historique verifie',
    X6_semantic_similarity: 'Similarite semantique',
    X7_verified_reputation: 'Reputation verifiee',
  }
  return labels[variable] ?? variable
}

function formatBassLevel(level: BassShadowContribution['level']): string {
  const labels: Record<BassShadowContribution['level'], string> = {
    LOW: 'faible',
    MEDIUM: 'moyen',
    HIGH: 'eleve',
  }
  return labels[level]
}

function formatCoverageLabel(observedCount: number, applicableCount: number): string {
  if (applicableCount <= 0) return 'non applicable'
  const ratio = observedCount / applicableCount
  if (ratio >= 1) return 'complete'
  if (ratio >= 0.5) return 'partielle'
  if (ratio > 0) return 'limitee'
  return 'indisponible'
}

function formatContributionEffect(
  contribution: BassShadowContribution,
): string {
  if (contribution.leave_one_out_probability_delta > 0) {
    return "favorise l'estimation"
  }
  if (contribution.leave_one_out_probability_delta < 0) {
    return "reduit l'estimation"
  }
  return 'effet local neutre'
}

function formatSignedPoints(contribution: BassShadowContribution): string {
  const points = contribution.leave_one_out_probability_delta * 100
  const prefix = points > 0 ? '+' : ''
  return `${prefix}${points.toFixed(1)} pts`
}
