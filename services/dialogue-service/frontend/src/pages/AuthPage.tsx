import { useState } from 'react'
import { Link, Navigate } from 'react-router-dom'
import { ArrowLeft } from 'lucide-react'

import { PageHeader, SectionCard, StatusBadge } from '@/components/shared'
import { ModeToggle } from '@/components/theme/mode-toggle'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import type { AuthWorkspaceState, LoginRequest, RegisterRequest } from '@/types/api'

export function AuthPage(props: {
  auth: AuthWorkspaceState
  pending: boolean
  error: string | null
  onLogin: (credentials: LoginRequest) => Promise<void>
  onRegister: (payload: RegisterRequest) => Promise<void>
}) {
  const [loginEmail, setLoginEmail] = useState('')
  const [loginPassword, setLoginPassword] = useState('')
  const [registerForm, setRegisterForm] = useState<RegisterRequest>({
    full_name: '',
    company_name: '',
    legal_form: '',
    country: 'Maroc',
    city_region: '',
    primary_sector: '',
    representative_name: '',
    short_activity_description: '',
    email: '',
    password: '',
  })

  const setRegisterField = (field: keyof RegisterRequest, value: string) => {
    setRegisterForm((previous) => ({ ...previous, [field]: value }))
  }

  if (props.auth.accessToken && props.auth.user) {
    return <Navigate replace to="/tableau-de-bord" />
  }

  return (
    <div className="bg-background min-h-dvh">
      <header className="bg-background/85 sticky top-0 z-30 border-b backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-[88rem] items-center justify-between px-5 sm:px-6 lg:px-8">
          <Link to="/" className="flex items-center gap-3" aria-label="Accueil Partenariat Intelligent">
            <span className="bg-primary text-primary-foreground flex size-9 items-center justify-center rounded-lg text-sm font-bold">
              PI
            </span>
            <span className="leading-tight">
              <span className="block text-sm font-semibold">Partenariat Intelligent</span>
              <span className="text-muted-foreground block text-xs">Console B2B</span>
            </span>
          </Link>
          <div className="flex items-center gap-2">
            <Button asChild variant="ghost" size="sm">
              <Link to="/">
                <ArrowLeft className="size-4" />
                Retour au site
              </Link>
            </Button>
            <ModeToggle />
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[88rem] space-y-4 px-5 py-8 sm:px-6 lg:px-8 lg:py-12">
      <PageHeader
        eyebrow="Espace securise"
        title="Connexion au workspace entreprise"
        description="Le conseil, les offres, le matching, les documents et les candidatures sont accessibles uniquement depuis un compte entreprise authentifie."
        aside={
          <>
            <StatusBadge tone="success">Donnees protegees</StatusBadge>
            <StatusBadge tone="accent">Contexte entreprise</StatusBadge>
          </>
        }
        highlights={[
          { label: 'Conseil', value: 'Historique prive' },
          { label: 'Pilotage', value: 'Offres et documents' },
          { label: 'Identite', value: 'Compte entreprise' },
        ]}
        signal="L'authentification protege le contexte, l'historique des echanges et les donnees metier de chaque entreprise."
      />

      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard
          title="Se connecter"
          subtitle="Retrouvez votre entreprise, vos brouillons et vos artefacts prives."
        >
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault()
              void props.onLogin({
                email: loginEmail,
                password: loginPassword,
              })
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="login-email">Email</Label>
              <Input
                id="login-email"
                type="email"
                value={loginEmail}
                onChange={(event) => {
                  setLoginEmail(event.target.value)
                }}
                placeholder="vous@entreprise.ma"
                required
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="login-password">Mot de passe</Label>
              <Input
                id="login-password"
                type="password"
                value={loginPassword}
                onChange={(event) => {
                  setLoginPassword(event.target.value)
                }}
                placeholder="Au moins 8 caracteres"
                required
              />
            </div>
            {props.error ? (
              <p className="text-destructive text-sm">{props.error}</p>
            ) : null}
            <Button type="submit" disabled={props.pending} className="w-full">
              {props.pending ? 'Connexion...' : 'Se connecter'}
            </Button>
          </form>
        </SectionCard>

        <SectionCard
          title="Creer un compte entreprise"
          subtitle="Un compte cree directement un profil entreprise minimal et utilisable, pas seulement un acces technique."
        >
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault()
              void props.onRegister(registerForm)
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="register-company">Entreprise *</Label>
              <Input
                id="register-company"
                value={registerForm.company_name}
                onChange={(event) => setRegisterField('company_name', event.target.value)}
                placeholder="Smart Automation Technology"
                required
              />
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="register-legal">Forme juridique *</Label>
                <Input
                  id="register-legal"
                  value={registerForm.legal_form}
                  onChange={(event) => setRegisterField('legal_form', event.target.value)}
                  placeholder="SARL, SA, SAS..."
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="register-sector">Secteur principal *</Label>
                <Input
                  id="register-sector"
                  value={registerForm.primary_sector}
                  onChange={(event) => setRegisterField('primary_sector', event.target.value)}
                  placeholder="logistique industrielle"
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="register-country">Pays *</Label>
                <Input
                  id="register-country"
                  value={registerForm.country}
                  onChange={(event) => setRegisterField('country', event.target.value)}
                  placeholder="Maroc"
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="register-city">Ville / region *</Label>
                <Input
                  id="register-city"
                  value={registerForm.city_region}
                  onChange={(event) => setRegisterField('city_region', event.target.value)}
                  placeholder="Casablanca"
                  required
                />
              </div>
            </div>
            <div className="space-y-2">
              <Label htmlFor="register-rep">Nom du representant *</Label>
              <Input
                id="register-rep"
                value={registerForm.representative_name}
                onChange={(event) => setRegisterField('representative_name', event.target.value)}
                placeholder="Nom et fonction du responsable"
                required
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="register-activity">Activite (courte)</Label>
              <Input
                id="register-activity"
                value={registerForm.short_activity_description ?? ''}
                onChange={(event) =>
                  setRegisterField('short_activity_description', event.target.value)
                }
                placeholder="Ce que fait votre entreprise en une phrase"
              />
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="register-email">Email *</Label>
                <Input
                  id="register-email"
                  type="email"
                  value={registerForm.email}
                  onChange={(event) => setRegisterField('email', event.target.value)}
                  placeholder="vous@entreprise.ma"
                  required
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="register-password">Mot de passe *</Label>
                <Input
                  id="register-password"
                  type="password"
                  value={registerForm.password}
                  onChange={(event) => setRegisterField('password', event.target.value)}
                  placeholder="Au moins 8 caracteres"
                  required
                />
              </div>
            </div>
            {props.error ? (
              <p className="text-destructive text-sm">{props.error}</p>
            ) : null}
            <Button type="submit" disabled={props.pending} className="w-full">
              {props.pending ? 'Creation...' : 'Creer le compte entreprise'}
            </Button>
          </form>
        </SectionCard>
      </div>
      </main>
    </div>
  )
}
