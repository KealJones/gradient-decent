// Counts which word follows which in a big text file, for make_font.py.
//
// Build: g++ -O3 -march=native -o /tmp/count_words tools/count_words.cpp
// Usage: /tmp/count_words corpus.txt blocked.txt 4000 counts
// Writes counts/vocab.tsv (word, count, 1 if it keeps its capital mid-sentence) and counts/{1,2,3,4}.bin.
//
// The commonest words get numbers from 5 up; 1 to 4 are . , ! ? and 0 is anything else. In N.bin a run of N + 1 words is
// packed 12 bits a word into one 64-bit number, followed by how often it was seen. Sorting the packed numbers does the
// counting, and leaves every context's followers side by side.
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;

const string PUNCT = ".,!?";
const int MIN_COUNT = 3;

bool letter(char c) { return isalpha((unsigned char)c); }

// Calls word(token) for every word and . , ! ? in a line, and gap() for anything that breaks up the text.
template <class Word, class Gap> void tokens(const string &s, Word word, Gap gap) {
  size_t n = s.size();
  for (size_t i = 0; i < n;) {
    if (letter(s[i])) {
      size_t j = i;
      while (j < n && (letter(s[j]) || (s[j] == '\'' && j + 1 < n && letter(s[j + 1])))) j++;
      word(s.substr(i, j - i));
      i = j;
    } else if (PUNCT.find(s[i]) != string::npos) {
      size_t j = i;
      while (j < n && s[j] == s[i]) j++;
      if (j - i > 1 && s[i] == '.') gap(); // "..." is a pause, not three full stops
      else word(s.substr(i, 1));
      i = j;
    } else {
      if (isdigit((unsigned char)s[i])) gap();
      i++;
    }
  }
}

string lower(string s) {
  for (char &c : s) c = tolower((unsigned char)c);
  return s;
}

int main(int argc, char **argv) {
  string corpus = argv[1], out = argv[4], line;
  size_t size = stoul(argv[3]);
  unordered_set<string> blocked;
  for (ifstream f(argv[2]); getline(f, line);) blocked.insert(lower(line));

  struct Seen { uint64_t all = 0, capital = 0, small = 0; };
  unordered_map<string, Seen> seen;
  for (ifstream f(corpus); getline(f, line);) {
    bool middle = false; // capitals only mean something in the middle of a sentence
    tokens(line, [&](const string &w) {
      if (!letter(w[0])) { middle = w == ","; return; }
      Seen &s = seen[lower(w)];
      s.all++;
      if (middle) (isupper((unsigned char)w[0]) ? s.capital : s.small)++;
      middle = true;
    }, [&] { middle = false; });
  }
  vector<pair<uint64_t, string>> ranked;
  for (auto &[w, s] : seen)
    if (!blocked.count(w) && (w.size() > 1 || w == "a" || w == "i")) ranked.push_back({s.all, w});
  sort(ranked.rbegin(), ranked.rend());
  if (ranked.size() > size) ranked.resize(size);

  unordered_map<string, uint16_t> number;
  for (int i = 0; i < 4; i++) number[PUNCT.substr(i, 1)] = i + 1;
  ofstream vocab(out + "/vocab.tsv");
  for (size_t i = 0; i < ranked.size(); i++) {
    const Seen &s = seen[ranked[i].second];
    number[ranked[i].second] = i + 5;
    vocab << ranked[i].second << '\t' << s.all << '\t' << (s.capital > s.small) << '\n';
  }

  vector<uint16_t> ids;
  for (ifstream f(corpus); getline(f, line);) {
    tokens(line, [&](const string &w) {
      auto hit = number.find(lower(w));
      ids.push_back(hit == number.end() ? 0 : hit->second);
    }, [&] { ids.push_back(0); });
    if (ids.empty() || ids.back() == 0 || ids.back() > 4) ids.push_back(0); // no full stop: a line that was cut off
  }
  seen.clear();
  printf("%zu words and marks\n", ids.size());

  vector<uint64_t> keys;
  for (int n = 1; n <= 4; n++) {
    keys.clear();
    uint64_t key = 0, mask = (1ull << (12 * (n + 1))) - 1;
    int good = 0;
    for (uint16_t id : ids) {
      key = (key << 12 | id) & mask;
      good = id ? good + 1 : 0;
      if (good > n) keys.push_back(key);
    }
    sort(keys.begin(), keys.end());
    FILE *f = fopen((out + "/" + to_string(n) + ".bin").c_str(), "wb");
    size_t kept = 0;
    for (size_t i = 0, j; i < keys.size(); i = j) {
      for (j = i; j < keys.size() && keys[j] == keys[i];) j++;
      uint64_t row[2] = {keys[i], j - i};
      if (j - i >= MIN_COUNT) fwrite(row, 8, 2, f), kept++;
    }
    fclose(f);
    printf("%d: %zu kept of %zu\n", n, kept, keys.size());
  }
}
