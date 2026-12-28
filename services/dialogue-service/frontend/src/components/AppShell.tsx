import type { PropsWithChildren } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import {
  Activity,
  Building2,
  Compass,
  FileText,
  Inbox,
  Layers,
  LayoutDashboard,
  type LucideIcon,
  ScrollText,
  Search,
  Send,
  Store,
  Target,
} from 'lucide-react'

import { ModeToggle } from '@/components/theme/mode-toggle'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Separator } from '@/components/ui/separator'
import type { PlatformUiState } from '@/hooks/usePlatformState'
import type { AuthWorkspaceState } from '@/types/api'
import { cn } from '@/lib/utils'

interface AppShellProps {
  auth: AuthWorkspaceState
  ui: PlatformUiState
  offersCount: number
  hasMatching: boolean
  hasDocuments: boolean
  isAuthenticated: boolean
  onLogout: () => void
  onStartNewOffer?: () => void
}

interface NavItem {
  key: string
  to: string
  label: string
  caption: string
  deck: string
  icon: LucideIcon
  /** Routes such as the dashboard should not match child paths. */
  exact?: boolean
}

interface NavSection {
  title: string
  items: NavItem[]
}

// Business-first navigation: the daily activity spaces lead, the operating
// tools follow. Every historical route stays reachable.
const navigationSections: NavSection[] = [
  {
    title: 'Activite',
    items: [
      {
        key: 'dashboard',
        to: '/tableau-de-bord',
        label: 'Tableau de bord',
        caption: 'Vue d ensemble',
        deck: "L'etat de l'activite de votre entreprise en un ecran",
        icon: LayoutDashboard,
        exact: true,
      },
      {
        key: 'mes-offres',
        to: '/mes-offres',
        label: 'Mes offres',
        caption: 'Creation et pilotage',
        deck: 'Ce que votre entreprise cree, structure, publie et gere',
        icon: Layers,
      },
      {
        key: 'mes-soumissions',
        to: '/mes-soumissions',
        label: 'Mes soumissions',
        caption: 'Candidatures envoyees',
        deck: 'Les candidatures envoyees aux offres des autres entreprises',
        icon: Send,
      },
      {
        key: 'marche',
        to: '/marche',
        label: 'Marche',
        caption: 'Opportunites externes',
        deck: 'Offres ouvertes, annuaire et opportunites recommandees',
        icon: Store,
      },
    ],
  },
  {
    title: 'Outils',
    items: [
      {
        key: 'conseil',
        to: '/conseil',
        label: 'Conseil',
        caption: 'Lecture seule',
        deck: 'Guidance juridique et business avant execution',
        icon: Compass,
      },
      {
        key: 'offre',
        to: '/offre',
        label: 'Assistant Offre',
        caption: 'Conversation et pilotage',
        deck: "Structuration, revue et declenchement des workflows d'offre",
        icon: ScrollText,
      },
      {
        key: 'matching',
        to: '/matching',
        label: 'Matching',
        caption: 'Aide a la decision',
        deck: 'Lecture comparative, shortlist et priorisation des candidats',
        icon: Target,
      },
      {
        key: 'documents',
        to: '/documents',
        label: 'Documents',
        caption: 'Artefacts generes',
        deck: 'Revue documentaire, contexte et restitution des livrables',
        icon: FileText,
      },
      {
        key: 'soumissions',
        to: '/soumissions',
        label: 'Candidatures recues',
        caption: 'Cote proprietaire',
        deck: 'Publier une offre et suivre les candidatures recues',
        icon: Inbox,
      },
      {
        key: 'annuaire',
        to: '/annuaire',
        label: 'Annuaire',
        caption: 'Repertoire entreprises',
        deck: 'Rechercher et inspecter les entreprises de la plateforme',
        icon: Search,
      },
      {
        key: 'mon-entreprise',
        to: '/mon-entreprise',
        label: 'Mon entreprise',
        caption: 'Profil et completude',
        deck: 'Completer et consulter le profil de votre entreprise',
        icon: Building2,
      },
      {
        key: 'technique',
        to: '/technique',
        label: 'Technique',
        caption: 'Diagnostic et payloads',
        deck: 'Observabilite et verification des contrats applicatifs',
        icon: Activity,
      },
    ],
  },
]

const navigation: NavItem[] = navigationSections.flatMap((section) => section.items)

export function AppShell(props: PropsWithChildren<AppShellProps>) {
  const location = useLocation()
  const isOfferManagementWorkspace = /^\/mes-offres\/[^/]+\/gerer\/?$/.test(
    location.pathname,
  )
  const visibleSections = props.isAuthenticated
    ? navigationSections
    : navigationSections
        .map((section) => ({
          ...section,
          items: section.items.filter((item) => item.key === 'conseil'),
        }))
        .filter((section) => section.items.length > 0)
  const currentModule =
    navigation.find((item) =>
      item.exact
        ? location.pathname === item.to
        : item.to !== '/' && location.pathname.startsWith(item.to),
    ) ?? navigation[0]

  const healthOk = props.ui.health?.status === 'ok'

  return (
    <div
      className={cn(
        'bg-background grid h-dvh min-h-0',
        isOfferManagementWorkspace
          ? 'grid-cols-1'
          : 'lg:grid-cols-[260px_minmax(0,1fr)]',
      )}
    >
      <aside
        className={cn(
          'bg-sidebar border-sidebar-border hidden flex-col border-r lg:flex',
          isOfferManagementWorkspace && 'lg:hidden',
        )}
      >
        <div className="flex h-16 items-center gap-3 px-5">
          <div className="bg-primary text-primary-foreground flex size-9 items-center justify-center rounded-lg text-sm font-bold">
            PI
          </div>
          <div className="leading-tight">
            <p className="text-sidebar-foreground text-sm font-semibold">
              Partenariat
            </p>
            <p className="text-muted-foreground text-xs">Console B2B</p>
          </div>
        </div>

        <Separator className="bg-sidebar-border" />

        <nav
          className="flex-1 space-y-4 overflow-y-auto p-3"
          aria-label="Navigation principale"
        >
          {visibleSections.map((section) => (
            <div key={section.title} className="space-y-1">
              <p className="text-muted-foreground px-3 pb-1 text-[0.65rem] font-semibold tracking-[0.14em] uppercase">
                {section.title}
              </p>
              {section.items.map((item) => {
                const Icon = item.icon
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.exact}
                    onClick={() => {
                      if (item.key === 'offre') {
                        props.onStartNewOffer?.()
                      }
                    }}
                    className={({ isActive }) =>
                      cn(
                        'group flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors',
                        isActive
                          ? 'bg-sidebar-accent text-sidebar-accent-foreground'
                          : 'text-muted-foreground hover:bg-sidebar-accent/60 hover:text-sidebar-foreground',
                      )
                    }
                  >
                    {({ isActive }) => (
                      <>
                        <Icon
                          className={cn(
                            'size-4 shrink-0',
                            isActive ? 'text-primary' : 'text-muted-foreground',
                          )}
                        />
                        <span className="flex-1 truncate">{item.label}</span>
                        {item.key === 'mes-offres' && props.offersCount > 0 ? (
                          <Badge variant="muted" className="tabular-nums">
                            {props.offersCount}
                          </Badge>
                        ) : null}
                      </>
                    )}
                  </NavLink>
                )
              })}
            </div>
          ))}
        </nav>

        <Separator className="bg-sidebar-border" />

        <div className="p-3">
          <div className="border-sidebar-border bg-sidebar-accent/40 rounded-lg border p-3">
            <div className="flex items-center justify-between">
              <span className="text-muted-foreground text-xs font-medium tracking-wide uppercase">
                Backend
              </span>
              <span className="flex items-center gap-1.5">
                <span
                  className={cn(
                    'size-1.5 rounded-full',
                    healthOk ? 'bg-success' : 'bg-warning',
                  )}
                />
                <span className="text-xs font-medium">
                  {props.ui.health?.status ?? 'indisponible'}
                </span>
              </span>
            </div>
            <p className="text-muted-foreground mt-2 truncate font-mono text-xs">
              NLI: {props.ui.health?.model ?? '-'}
            </p>
          </div>
        </div>
      </aside>

      <div className="flex min-h-0 min-w-0 flex-col">
        <header
          className={cn(
            'bg-background/80 supports-[backdrop-filter]:bg-background/60 sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b px-5 backdrop-blur',
            isOfferManagementWorkspace && 'hidden',
          )}
        >
          <div className="flex min-w-0 items-center gap-3">
            <div className="bg-primary text-primary-foreground flex size-7 items-center justify-center rounded-md text-xs font-bold lg:hidden">
              PI
            </div>
            <div className="min-w-0">
              <p className="text-muted-foreground text-[0.7rem] font-medium tracking-[0.14em] uppercase">
                {currentModule.caption}
              </p>
              <h2 className="truncate text-sm font-semibold">
                {currentModule.label}
              </h2>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="hidden text-right sm:block">
              <p className="text-xs font-medium">
                {props.auth.user?.company_name ?? 'Acces public'}
              </p>
              <p className="text-muted-foreground text-[0.7rem]">
                {props.auth.user?.email ?? 'Compte entreprise requis'}
              </p>
            </div>
            <div className="text-muted-foreground hidden items-center gap-2 text-xs sm:flex">
              {props.hasMatching ? (
                <Badge variant="outline">Matching</Badge>
              ) : null}
              {props.hasDocuments ? (
                <Badge variant="outline">Document</Badge>
              ) : null}
            </div>
            {props.isAuthenticated ? (
              <Button variant="outline" size="sm" onClick={props.onLogout}>
                Deconnexion
              </Button>
            ) : (
              <Button asChild variant="outline" size="sm">
                <NavLink to="/connexion">Connexion</NavLink>
              </Button>
            )}
            <ModeToggle />
          </div>
        </header>

        <main
          className={cn(
            'mx-auto flex w-full min-h-0 flex-1 flex-col',
            isOfferManagementWorkspace
              ? 'max-w-none overflow-hidden p-0'
              : 'max-w-[88rem] overflow-y-auto p-5 sm:p-6 lg:p-8',
          )}
        >
          {props.children}
        </main>
      </div>
    </div>
  )
}
