import { Link } from 'react-router-dom'
import {
  ArrowRight,
  CheckCircle2,
  Clock3,
  FilePlus2,
  Inbox,
  Layers,
  Megaphone,
  Search,
  Send,
  Sparkles,
  Store,
  XCircle,
  type LucideIcon,
} from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PageHeader, StatusBadge } from '@/components/shared'
import { useBusinessWorkspace } from '@/hooks/useBusinessWorkspace'
import { cn } from '@/lib/utils'

const PENDING_SUBMISSION_STATUSES = new Set(['received', 'en_revue'])

export function DashboardPage(props: {
  authToken: string | null
  accountName?: string | null
  onStartNewOffer?: () => void
}) {
  const workspace = useBusinessWorkspace(props.authToken)

  const publishedOffers = workspace.offers.filter(
    (offer) => offer.publication_status === 'published',
  )
  const activeOffers = workspace.offers.filter(
    (offer) => offer.publication_status === 'draft',
  )
  const receivedApplications = workspace.offers.reduce(
    (sum, offer) => sum + (offer.submissions_count ?? 0),
    0,
  )
  const pendingSent = workspace.sentSubmissions.filter((item) =>
    PENDING_SUBMISSION_STATUSES.has(item.status),
  )
  const acceptedSent = workspace.sentSubmissions.filter(
    (item) => item.status === 'acceptee',
  )
  const refusedSent = workspace.sentSubmissions.filter(
    (item) => item.status === 'refusee',
  )

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Tableau de bord"
        title={`Activite de ${props.accountName || 'votre entreprise'}`}
        description="Trois espaces metier : les offres que vous pilotez, les candidatures que vous envoyez, et les opportunites du marche."
        aside={<StatusBadge tone="accent">Console B2B</StatusBadge>}
      />

      <div className="grid gap-5 xl:grid-cols-3">
        {/* ----------------------------- Mes offres ----------------------------- */}
        <DashboardCard
          icon={Layers}
          title="Mes offres"
          description="Ce que votre entreprise cree, structure, publie et gere."
          metrics={[
            { label: 'En cours', value: activeOffers.length },
            { label: 'Publiees', value: publishedOffers.length },
            { label: 'Candidatures recues', value: receivedApplications },
          ]}
          primaryAction={
            props.onStartNewOffer ? (
              <Button size="sm" onClick={props.onStartNewOffer}>
                <FilePlus2 className="size-4" />
                Deposer une offre
              </Button>
            ) : (
              <Button asChild size="sm">
                <Link to="/offre">
                  <FilePlus2 className="size-4" />
                  Deposer une offre
                </Link>
              </Button>
            )
          }
          shortcuts={[
            { to: '/mes-offres', label: 'Offres en cours', icon: Clock3 },
            { to: '/mes-offres?statut=publiee', label: 'Offres publiees', icon: Megaphone },
            { to: '/soumissions', label: 'Candidatures recues', icon: Inbox },
          ]}
        />

        {/* --------------------------- Mes soumissions -------------------------- */}
        <DashboardCard
          icon={Send}
          title="Mes soumissions"
          description="Les candidatures envoyees par votre entreprise aux offres des autres."
          metrics={[
            { label: 'Envoyees', value: workspace.sentSubmissions.length },
            { label: 'En attente', value: pendingSent.length },
            { label: 'Acceptees', value: acceptedSent.length },
          ]}
          primaryAction={
            <Button asChild size="sm" variant="outline">
              <Link to="/mes-soumissions">
                Suivre mes candidatures
                <ArrowRight className="size-4" />
              </Link>
            </Button>
          }
          shortcuts={[
            { to: '/mes-soumissions?statut=attente', label: 'En attente de reponse', icon: Clock3 },
            { to: '/mes-soumissions?statut=acceptee', label: 'Acceptees', icon: CheckCircle2 },
            {
              to: '/mes-soumissions?statut=refusee',
              label: `Refusees (${refusedSent.length})`,
              icon: XCircle,
            },
          ]}
        />

        {/* -------------------------------- Marche ------------------------------ */}
        <DashboardCard
          icon={Store}
          title="Marche"
          description="Les opportunites externes ouvertes a votre entreprise."
          metrics={[
            { label: 'Offres ouvertes', value: workspace.marketplace.length },
            {
              label: 'Avec RFP',
              value: workspace.marketplace.filter((offer) => offer.has_public_rfp).length,
            },
          ]}
          primaryAction={
            <Button asChild size="sm" variant="outline">
              <Link to="/marche">
                Explorer le marche
                <ArrowRight className="size-4" />
              </Link>
            </Button>
          }
          shortcuts={[
            { to: '/marche', label: 'Offres ouvertes', icon: Store },
            { to: '/annuaire', label: 'Annuaire des entreprises', icon: Search },
            { to: '/marche?vue=recommandees', label: 'Opportunites recommandees', icon: Sparkles },
          ]}
        />
      </div>
    </div>
  )
}

interface DashboardMetric {
  label: string
  value: number | string
}

interface DashboardShortcut {
  to: string
  label: string
  icon: LucideIcon
}

function DashboardCard(props: {
  icon: LucideIcon
  title: string
  description: string
  metrics: DashboardMetric[]
  primaryAction: React.ReactNode
  shortcuts: DashboardShortcut[]
}) {
  const Icon = props.icon
  return (
    <section className="border-border bg-card flex h-full flex-col rounded-2xl border p-6 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div className="bg-primary/10 text-primary flex size-11 items-center justify-center rounded-xl">
          <Icon className="size-5" />
        </div>
        {props.primaryAction}
      </div>
      <h2 className="mt-4 text-lg font-semibold">{props.title}</h2>
      <p className="text-muted-foreground mt-1 text-sm leading-relaxed">
        {props.description}
      </p>

      <div
        className={cn(
          'mt-5 grid gap-3',
          props.metrics.length >= 3 ? 'grid-cols-3' : 'grid-cols-2',
        )}
      >
        {props.metrics.map((metric) => (
          <div
            key={metric.label}
            className="border-border bg-background/50 rounded-xl border px-3 py-2.5"
          >
            <p className="text-xl font-semibold tabular-nums">{metric.value}</p>
            <p className="text-muted-foreground mt-0.5 text-[0.68rem] leading-tight font-medium tracking-wide uppercase">
              {metric.label}
            </p>
          </div>
        ))}
      </div>

      <nav className="border-border mt-auto space-y-1 border-t pt-4" aria-label={props.title}>
        {props.shortcuts.map((shortcut) => {
          const ShortcutIcon = shortcut.icon
          return (
            <Link
              key={shortcut.to + shortcut.label}
              to={shortcut.to}
              className="text-foreground/90 hover:bg-accent hover:text-accent-foreground flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors"
            >
              <ShortcutIcon className="text-muted-foreground size-4" />
              <span className="flex-1">{shortcut.label}</span>
              <ArrowRight className="text-muted-foreground size-3.5" />
            </Link>
          )
        })}
      </nav>
    </section>
  )
}
