import { AppShell } from './components/AppShell';
import { AppProvider, useApp } from './context/AppContext';
import { VoiceAssistantProvider } from './context/VoiceAssistantContext';
import { BlintModePage } from './pages/BlintModePage';
import { ExplorePage } from './pages/ExplorePage';
import { HistoryPage } from './pages/HistoryPage';
import { HomePage } from './pages/HomePage';
import { LanguageLearningPage } from './pages/LanguageLearningPage';
import { MyLearningPage } from './pages/MyLearningPage';
import { SettingsPage } from './pages/SettingsPage';
import { TutorPage } from './pages/TutorPage';

function ActivePageView() {
  const { currentPage } = useApp();

  switch (currentPage) {
    case 'home':
      return <HomePage />;
    case 'tutor':
      return <TutorPage />;
    case 'blint':
      return <BlintModePage />;
    case 'explore':
      return <ExplorePage />;
    case 'languages':
      return <LanguageLearningPage />;
    case 'learning':
      return <MyLearningPage />;
    case 'history':
      return <HistoryPage />;
    case 'settings':
      return <SettingsPage />;
    default:
      return <HomePage />;
  }
}

export default function App() {
  return (
    <AppProvider>
      <VoiceAssistantProvider>
        <AppShell>
          <ActivePageView />
        </AppShell>
      </VoiceAssistantProvider>
    </AppProvider>
  );
}
