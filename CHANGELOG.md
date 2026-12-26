# Changelog

## 0.2.0

Breaking: constructors, searches and several metrics return `Result<_, QueueError>`.

- Erlang C and M/M/c no longer return NaN above about 170 servers.
- Server searches are bounded, and can return a count the old search skipped (one server for load 0.5).
- Closed-network visit ratios are correct for periodic routing (a star gave equal ratios).
- Preemptive priority times are correct when classes have different service rates.
- Priority level 0 works; overloaded classes wait for ever instead of a negative time.
- Unreachable states and overload no longer give wrong birth-death or network numbers.
- Licence field is MIT, matching the LICENSE file.
