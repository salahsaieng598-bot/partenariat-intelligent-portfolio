import {
  Navigate,
  Outlet,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom'

import { AppShell } from '../components/AppShell'
import { ChatDock } from '../components/ChatDock'
import { usePlatformState } from '../hooks/usePlatformState'
import { AdvisoryPage } from '../pages/AdvisoryPage'
import { AuthPage } from '../pages/AuthPage'
import { DashboardPage } from '../pages/DashboardPage'
import { DirectoryPage } from '../pages/DirectoryPage'
import { DocumentsPage } from '../pages/DocumentsPage'
import { EnterprisePage } from '../pages/EnterprisePage'
import { LandingPage } from '../pages/LandingPage'
import { MarketplaceApplyPage } from '../pages/MarketplaceApplyPage'
import { MarketplaceOfferPage } from '../pages/MarketplaceOfferPage'
import { MarketplacePage } from '../pages/MarketplacePage'
import { MatchingPage } from '../pages/MatchingPage'
import { MySubmissionsPage } from '../pages/MySubmissionsPage'
import { OfferManagementPage } from '../pages/OfferManagementPage'
import { OffersPage } from '../pages/OffersPage'
import { OperationalPage } from '../pages/OperationalPage'
import { SubmissionsPage } from '../pages/SubmissionsPage'
import { TechnicalPage } from '../pages/TechnicalPage'

export function App() {
  const platform = usePlatformState()
  const navigate = useNavigate()
  const location = useLocation()
  const isPublicSurface =
    location.pathname === '/' || location.pathname === '/connexion'

  // Bind matching and management views to one persisted offer, never to the
  // last conversation that happened to be open.
  const openOfferMatching = (offer: { offre_id: string; session_id: string }) => {
    platform.bindOffer(offer)
    navigate('/matching')
  }

  const manageOffer = (offer: { offre_id: string; session_id: string }) => {
    platform.bindOffer(offer)
    platform.closeChat()
    navigate(`/mes-offres/${encodeURIComponent(offer.offre_id)}/gerer`)
  }

  return (
    <>
      <Routes>
        <Route
          element={
            <LandingPage
              accountName={platform.auth.user?.company_name ?? null}
              isAuthenticated={platform.isAuthenticated}
            />
          }
          path="/"
        />
        <Route
          element={
            <AuthPage
              auth={platform.auth}
              pending={platform.ui.authPending}
              error={platform.ui.authError}
              onLogin={platform.login}
              onRegister={platform.register}
            />
          }
          path="/connexion"
        />

        <Route element={<PrivateRoute isAuthenticated={platform.isAuthenticated} />}>
          <Route
            element={
              <AppShell
                auth={platform.auth}
                hasDocuments={Boolean(platform.operational.lastDocgenResult)}
                hasMatching={Boolean(platform.operational.lastMatchingResult)}
                isAuthenticated={platform.isAuthenticated}
                onLogout={platform.logout}
                onStartNewOffer={platform.startNewOperationalOffer}
                offersCount={platform.offers.length}
                ui={platform.ui}
              >
                <Outlet />
              </AppShell>
            }
          >
            <Route
              element={
                <DashboardPage
                  authToken={platform.auth.accessToken}
                  accountName={platform.auth.user?.company_name ?? null}
                  onStartNewOffer={() => {
                    platform.startNewOperationalOffer()
                    navigate('/offre')
                  }}
                />
              }
              path="/tableau-de-bord"
            />
            <Route
              element={
                <AdvisoryPage
                  state={platform.advisory}
                  onOpenChat={platform.openAdvisoryChat}
                />
              }
              path="/conseil"
            />
            <Route
              element={
                <OperationalPage
                  pending={platform.ui.operationalPending}
                  state={platform.operational}
                  error={platform.ui.operationalError}
                  onFormChange={platform.updateOperationalForm}
                  onFormSubmit={platform.submitOperationalForm}
                  onResetSession={platform.resetOperationalSession}
                  onOpenChat={platform.openOperationalChat}
                  onStartNewOffer={platform.startNewOperationalOffer}
                />
              }
              path="/offre"
            />
            <Route
              element={
                <MatchingPage
                  matchingPayload={
                    platform.operational.latestResponse?.matching_payload ?? null
                  }
                  result={platform.operational.lastMatchingResult}
                  offreId={platform.operational.offreId}
                  authToken={platform.auth.accessToken}
                />
              }
              path="/matching"
            />
            <Route
              element={<DirectoryPage authToken={platform.auth.accessToken} />}
              path="/annuaire"
            />
            <Route
              element={<EnterprisePage authToken={platform.auth.accessToken} self />}
              path="/mon-entreprise"
            />
            <Route
              element={<EnterprisePage authToken={platform.auth.accessToken} />}
              path="/entreprise/:enterpriseId"
            />
            <Route
              element={
                <DocumentsPage
                  authToken={platform.auth.accessToken}
                  docgenContext={platform.operational.lastDocgenContext}
                  docgenResult={platform.operational.lastDocgenResult}
                />
              }
              path="/documents"
            />
            <Route
              element={
                <OffersPage
                  authToken={platform.auth.accessToken}
                  onManageOffer={manageOffer}
                  onOpenOfferChat={platform.openOfferChat}
                  onOpenOfferMatching={openOfferMatching}
                  onStartNewOffer={() => {
                    platform.startNewOperationalOffer()
                    navigate('/offre')
                  }}
                />
              }
              path="/mes-offres"
            />
            <Route
              element={
                <OfferManagementPage
                  accountName={platform.auth.user?.company_name ?? null}
                  authToken={platform.auth.accessToken}
                  platform={platform}
                />
              }
              path="/mes-offres/:offreId/gerer"
            />
            <Route
              element={
                <SubmissionsPage
                  authToken={platform.auth.accessToken}
                  onOpenOfferChat={platform.openOfferChat}
                />
              }
              path="/soumissions"
            />
            <Route
              element={<MySubmissionsPage authToken={platform.auth.accessToken} />}
              path="/mes-soumissions"
            />
            <Route
              element={<MarketplacePage authToken={platform.auth.accessToken} />}
              path="/marche"
            />
            <Route
              element={<MarketplaceOfferPage authToken={platform.auth.accessToken} />}
              path="/marche/offres/:offreId"
            />
            <Route
              element={
                <MarketplaceApplyPage
                  authToken={platform.auth.accessToken}
                  accountName={platform.auth.user?.company_name ?? null}
                  accountEmail={platform.auth.user?.email ?? null}
                />
              }
              path="/marche/offres/:offreId/postuler"
            />
            <Route
              element={
                <TechnicalPage
                  advisory={platform.advisory}
                  health={platform.ui.health}
                  healthError={platform.ui.healthError}
                  healthPending={platform.ui.healthPending}
                  onRefreshHealth={platform.refreshHealth}
                  operational={platform.operational}
                />
              }
              path="/technique"
            />
          </Route>
        </Route>

        <Route
          element={
            <Navigate
              replace
              to={platform.isAuthenticated ? '/tableau-de-bord' : '/'}
            />
          }
          path="*"
        />
      </Routes>

      {platform.isAuthenticated && !isPublicSurface ? (
        <ChatDock platform={platform} />
      ) : null}
    </>
  )
}

function PrivateRoute(props: { isAuthenticated: boolean }) {
  if (!props.isAuthenticated) {
    return <Navigate replace to="/connexion" />
  }
  return <Outlet />
}
