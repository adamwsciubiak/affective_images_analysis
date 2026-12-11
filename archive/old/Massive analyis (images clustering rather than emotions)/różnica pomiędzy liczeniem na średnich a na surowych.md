Różnica jest dość fundamentalna, ponieważ w obu przypadkach analizujesz nieco inne zjawisko psychologiczne. W pierwszym przypadku interesuje Cię przede wszystkim **profil emocjonalny obrazu**, natomiast w drugim — **zróżnicowanie indywidualnych reakcji emocjonalnych uczestników na obrazy**.

Co ważne, wybór podejścia może prowadzić do zupełnie innych wyników grupowania (clusteringu), a przede wszystkim do innych wniosków teoretycznych.

Rozważmy oba przypadki.

## **1. Średnie oceny emocji dla każdego obrazu**

Załóżmy, że masz 100 uczestników, 50 obrazów i 6 ocenianych emocji.

Dla każdego obrazu obliczasz średnią ocenę każdej emocji wśród wszystkich uczestników.

Otrzymujesz macierz:

\\[ 50\ \text{obrazów} \times 6\ \text{emocji} \\]

Przykładowo:

| Obraz | Radość | Smutek | Strach | Gniew | Wstręt | Zaskoczenie |
| ----- | ------ | ------ | ------ | ----- | ------ | ----------- |
| A     | 6.2    | 1.1    | 1.2    | 1.0   | 1.0    | 2.0         |
| B     | 1.0    | 6.0    | 1.2    | 1.0   | 1.1    | 1.5         |
| C     | 1.2    | 1.5    | 6.1    | 1.2   | 1.0    | 4.0         |
| D     | 5.8    | 1.3    | 1.1    | 1.0   | 1.2    | 2.2         |

Następnie przeprowadzasz clustering obrazów.

**Co właściwie identyfikujesz?**

Identyfikujesz grupy obrazów, które wywołują podobne przeciętne reakcje emocjonalne.

Przykładowo możesz uzyskać następujące klastry:

- Klast er 1: obrazy wywołujące przede wszystkim radość.
- Klaster 2: obrazy wywołujące przede wszystkim smutek.
- Klaster 3: obrazy wywołujące przede wszystkim strach.
- Klaster 4: obrazy wywołujące mieszane emocje.

Interpretacja psychologiczna:

> Obrazy należące do tego samego klastra charakteryzują się podobnym przeciętnym profilem emocjonalnym w badanej populacji.

**Ograniczenie:** tracisz informację o różnicach indywidualnych.

Wyobraź sobie dwa obrazy:

- Obraz A: połowa osób ocenia go jako bardzo pozytywny, a połowa jako bardzo negatywny.
- Obraz B: wszyscy oceniają go jako umiarkowanie pozytywny.

Mogą mieć identyczne średnie oceny, mimo że wywołują zupełnie inne reakcje wśród uczestników.

Clustering oparty na średnich nie będzie w stanie tego rozróżnić.

## **2. Surowe oceny poszczególnych uczestników**

W tym przypadku nie uśredniasz ocen. Zachowujesz wszystkie indywidualne odpowiedzi.

Masz zatem macierz:

\\[ (N \times 50) \times 6 \\]

gdzie N oznacza liczbę uczestników.

Przykładowo, dla 100 uczestników otrzymujesz:

\\[ 5000 \times 6 \\]

Każdy wiersz reprezentuje reakcję konkretnego uczestnika na konkretny obraz.

**Co właściwie identyfikujesz?**

To zależy od tego, co dokładnie poddasz clusteringowi.

Jeśli grupujesz obserwacje (uczestnik × obraz), identyfikujesz grupy indywidualnych reakcji emocjonalnych.

Możesz na przykład otrzymać klastry:

- Reakcje silnie pozytywne.
- Reakcje silnie negatywne.
- Reakcje związane ze strachem.
- Reakcje mieszane.
- Reakcje o niskiej intensywności emocjonalnej.

Interpretacja psychologiczna:

> Identyfikujemy charakterystyczne wzorce indywidualnych reakcji emocjonalnych na bodźce afektywne.

To jednak nie wszystko.

Jeżeli zamiast grupować obserwacje (uczestnik × obraz), pogrupujesz uczestników na podstawie ich odpowiedzi na wszystkie obrazy, możesz zidentyfikować np.:

- osoby o silnej reaktywności emocjonalnej;
- osoby reagujące przede wszystkim emocjami pozytywnymi;
- osoby wykazujące większą reaktywność na bodźce negatywne;
- osoby o stosunkowo niskiej reaktywności emocjonalnej.

To już jest zupełnie inne pytanie badawcze: dotyczy indywidualnych różnic w reaktywności emocjonalnej.

## **3. Najważniejsze różnice między podejściami**

| Właściwość                             | Średnie dla obrazów                | Surowe oceny                        |
| -------------------------------------- | ---------------------------------- | ----------------------------------- |
| Jednostka analizy                      | Obraz                              | Reakcja uczestnika na obraz         |
| Co grupujesz?                          | Obrazy                             | Indywidualne reakcje                |
| Co identyfikujesz?                     | Typy profili emocjonalnych obrazów | Typy reakcji emocjonalnych          |
| Uwzględniasz różnice indywidualne?     | Nie                                | Tak                                 |
| Wrażliwość na heterogeniczność reakcji | Niska                              | Wysoka                              |
| Liczba obserwacji                      | Liczba obrazów                     | Liczba uczestników × liczba obrazów |

## **4. Jest jeszcze trzecia możliwość, którą szczególnie warto rozważyć**

Moim zdaniem w Twoim przypadku warto zastanowić się nad podejściem, które pozwala zachować informację zarówno o obrazach, jak i o indywidualnych reakcjach uczestników.

Chodzi o **multilevel clustering lub modele mieszane (multilevel models)**, ewentualnie o podejścia wykorzystujące modele mieszaninowe (mixture models).

Dlaczego?

Wyobraź sobie następującą sytuację:

Masz dwa obrazy, które mają bardzo podobne średnie oceny emocji. Jednak:

- Obraz A wywołuje podobną reakcję u niemal wszystkich uczestników.
- Obraz B wywołuje bardzo silne emocje u części uczestników, a u pozostałych praktycznie żadnych.

Klasyczny clustering średnich ocen uzna te obrazy za podobne.

Tymczasem z psychologicznego punktu widzenia mogą one reprezentować dwa zupełnie różne zjawiska.

Można to przedstawić następująco:

**Obraz A — niska zmienność indywidualna**

Przykładowe oceny intensywności emocji

4

4

5

4

4

5

4

4

5

4

Średnia: 4,3 | Niska zmienność

**Obraz B — wysoka zmienność indywidualna**

Przykładowe oceny intensywności emocji

1

1

1

1

1

7

7

7

7

7

Średnia: 4,0 | Wysoka zmienność

Oba obrazy mają zbliżone średnie, ale zupełnie inną strukturę reakcji indywidualnych.

To może być bardzo interesujące z perspektywy badań nad emocjami.

Możesz bowiem badać nie tylko to, jakie emocje przeciętnie wywołują obrazy, ale również to, czy określone obrazy wywołują reakcje bardziej jednorodne, czy bardziej zróżnicowane.

## **5. Co bym rekomendował?**

Zależy to od głównego celu badania:

| Pytanie badawcze                                                                | Rekomendowane podejście                      |
| ------------------------------------------------------------------------------- | -------------------------------------------- |
| Jakie typy obrazów można wyróżnić ze względu na wywoływane emocje?              | Clustering średnich                          |
| Jakie typy reakcji emocjonalnych występują u uczestników?                       | Clustering surowych ocen                     |
| Czy istnieją różne profile osób pod względem reaktywności emocjonalnej?         | Clustering uczestników                       |
| Czy obrazy różnią się pod względem zgodności reakcji emocjonalnych uczestników? | Analiza wariancji / zmienności indywidualnej |
| Czy istnieją różne grupy uczestników reagujących odmiennie na te same obrazy?   | Modele mieszaninowe / modele latent class    |

## **6. Mam do Ciebie jedno ważne pytanie dotyczące celu badania**

Wydaje mi się, że wybór metody zależy przede wszystkim od tego, co chcesz ostatecznie odkryć.

Czy Twoim głównym celem jest:

**A.** Chcę pogrupować obrazy w kategorie na podstawie emocji, które wywołują (np. obrazy radosne, smutne, budzące strach).

**B.** Chcę zidentyfikować różne typy osób ze względu na ich sposób reagowania emocjonalnego na obrazy.

**C.** Chcę zidentyfikować różne typy reakcji emocjonalnych, niezależnie od tego, kto ich doświadcza i jaki obraz je wywołał.

**D.** Chcę zbadać, czy niektóre obrazy wywołują bardziej zróżnicowane reakcje emocjonalne niż inne.

**E.** Chciałbym jednocześnie pogrupować obrazy i uczestników, uwzględniając indywidualne różnice w reaktywności emocjonalnej.

**F.** Mam inny cel.

Chciałbym zobaczyć jakie grupy emocji wywołane przez obrazy można wyłonić. Tzn. nie tyle interesują mnie indywidualne profile osób, ani jakie emocje wywołuje który obraz, tylko ile można róznych reakcji emocjonalnych wyróżnić w ogóle (ile jest różnych grup emocji i czy te emocje tworzą clustry czy raczej są gradientem)\<br>

Prześlij

Na tej podstawie mogę zaproponować Ci konkretną strategię analizy, włącznie z odpowiednim algorytmem clusteringowym, strukturą macierzy danych i sposobem interpretacji wyników.